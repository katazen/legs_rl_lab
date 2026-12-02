// Exercise the production USB-CAN receiver without ROS, a real serial port or a motor.
#include "armcontrol/motor_protocol.h"

#include <pty.h>
#include <sys/ioctl.h>
#include <atomic>
#include <fstream>
#include <iostream>
#include <iterator>
#include <thread>
#include <vector>

using robot_motor::Motor;
using robot_motor::MotorControl;
using robot_motor::ReceiveFrame;
using Bytes = std::vector<uint8_t>;
using Clock = std::chrono::steady_clock;
constexpr std::array<uint8_t, 6> ids{1, 2, 3, 4, 6, 7};

void check(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error(what);
}

struct Bus {
  int master, slave;
  std::array<Motor, 6> motors;
  std::unique_ptr<MotorControl> controller;

  Bus() {
    char path[128];
    check(openpty(&master, &slave, path, nullptr, nullptr) == 0, "openpty");
    controller = std::make_unique<MotorControl>(std::make_shared<SerialPort>(path, B921600, 0));
    for (size_t i = 0; i < ids.size(); ++i) {
      motors[i].configure(ids[i], ids[i] + 16, {12.5, 45, 30});
      controller->addMotor(&motors[i]);
    }
  }
  ~Bus() { close(master); close(slave); }
  void poll() { controller->refresh_motor_status(motors[0]); }
  void inject(const Bytes& data) {
    check(::write(master, data.data(), data.size()) == static_cast<ssize_t>(data.size()), "inject at PTY master");
    // Wait for the line discipline, without consuming any of the driver's bytes.
    auto deadline = Clock::now() + std::chrono::seconds(1);
    int queued = 0;
    while (queued < static_cast<int>(data.size())) {
      check(ioctl(slave, FIONREAD, &queued) == 0, "FIONREAD");
      check(Clock::now() < deadline, "PTY did not receive the complete fixture");
      std::this_thread::yield();
    }
  }
};

Bytes frame(uint8_t id, uint16_t q, uint8_t cmd = 0x11, uint8_t err = 1) {
  return {0xaa, cmd, 8, static_cast<uint8_t>(16 + id), 0, 0, 0,
          static_cast<uint8_t>((err << 4) | id), static_cast<uint8_t>(q >> 8),
          static_cast<uint8_t>(q), 0x7f, 0xf8, 0x07, 32, 33, 0x55};
}

void append(Bytes& bytes, const Bytes& data) { bytes.insert(bytes.end(), data.begin(), data.end()); }

Bytes synthetic(size_t count, uint16_t start) {
  Bytes bytes;
  for (size_t i = 0; i < count; ++i)
    append(bytes, frame(ids[i % ids.size()], static_cast<uint16_t>(start + i)));
  return bytes;
}

Bytes load(const char* path) {
  std::ifstream input(path, std::ios::binary);
  check(input.good(), std::string("Cannot open ") + path);
  return Bytes(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
}

size_t count_latest(const Bytes& bytes, Bus& bus) {
  check(bytes.size() % sizeof(ReceiveFrame) == 0, "fixture is not whole feedback frames");
  std::array<ReceiveFrame, 6> last{};
  for (size_t i = 0; i < bytes.size(); i += sizeof(ReceiveFrame)) {
    ReceiveFrame f{};
    std::memcpy(&f, bytes.data() + i, sizeof(f));
    check(f.header == 0xaa && f.end == 0x55 && f.command == 0x11 && (f.flags & 0x3f) == 8,
          "invalid fixture feedback");
    const uint8_t id = f.can_id == 0 ? f.data[0] & 15 : f.can_id >= 16 ? f.can_id - 16 : f.can_id;
    const auto found = std::find(ids.begin(), ids.end(), id);
    check(found != ids.end(), "unknown fixture CAN ID");
    last[found - ids.begin()] = f;
  }
  size_t count = 0;
  for (size_t i = 0; i < ids.size(); ++i) {
    const auto& f = last[i];
    check(f.header == 0xaa, "fixture omitted a motor");
    auto& m = bus.motors[i];
    const auto position = std::lround((m.Get_Position() + 12.5) * 65535 / 25);
    const auto velocity = std::lround((m.Get_Velocity() + 45) * 4095 / 90);
    const auto effort = std::lround((m.Get_effort() + 30) * 4095 / 60);
    auto health = m.feedback_health();
    if (health[0] < 0.1 && health[1] == f.data[0] >> 4 &&
        health[2] == f.data[6] && health[3] == f.data[7] &&
        position == (f.data[1] << 8 | f.data[2]) && velocity == (f.data[3] << 4 | f.data[4] >> 4) &&
        effort == ((f.data[4] & 15) << 8 | f.data[5])) ++count;
  }
  return count;
}

void burst(const Bytes& left, const Bytes& right) {
  Bus l, r;
  l.inject(left);
  r.inject(right);
  l.poll();
  check(r.motors[0].feedback_health()[0] > 1e6, "reading left updated right");
  r.poll();
  size_t latest_l = count_latest(left, l), latest_r = count_latest(right, r);
  std::cout << "queued L/R " << left.size()/16 << "/" << right.size()/16
            << " frames, latest motor state after one poll L/R " << latest_l << "/6 " << latest_r << "/6\n";
  check(latest_l == 6 && latest_r == 6, "not all joint states reached their latest USB frame");
}

void corrupt_and_fragmented() {
  Bus bus;
  // A false AA header precedes a genuine frame less than 16 bytes later.
  Bytes data{0x00, 0xaa, 0x11, 8, 0x21, 0xff};
  append(data, frame(2, 1234));
  append(data, frame(2, 0, 0xee, 14));
  append(data, frame(3, 555, 0xee, 10));
  const auto next = frame(2, 5678);
  data.insert(data.end(), next.begin(), next.begin()+5);
  bus.inject(data);
  bus.poll();
  auto health = bus.motors[1].feedback_health();
  check(health[0] < .1 && health[1] == 14, "newer error behind telemetry was discarded");
  check(std::lround((bus.motors[1].Get_Position()+12.5)*65535/25) == 1234,
        "error packet overwrote position or false header ate subsequent telemetry");
  check(bus.motors[2].feedback_health()[0] > 1e6 && bus.motors[2].GetErrCode() == 10,
        "error-only frame refreshed position age or lost the diagnostic");
  bus.inject(Bytes(next.begin()+5, next.end()));
  bus.poll();
  check(std::lround((bus.motors[1].Get_Position()+12.5)*65535/25) == 5678 &&
        bus.motors[1].GetErrCode() == 1, "split frame did not complete with newest status");
  check(bus.motors[2].GetErrCode() == 10 && bus.motors[0].feedback_health()[0] > 1e6,
        "one motor changed the health of an unrelated motor");
  check(bus.motors[1].take_feedback_fault() == 14 && bus.motors[1].take_feedback_fault() == 0,
        "a later enabled frame hid a transient hard fault");
  Bytes edges;
  append(edges, frame(2, 6000, 0x11, 0));
  append(edges, frame(2, 6001));
  bus.inject(edges);
  bus.poll();
  check(bus.motors[1].take_feedback_fault() == -1 && bus.motors[1].GetErrCode() == 1,
        "enabled-to-disabled edge was lost inside a batch");
  check(bus.motors[2].take_feedback_fault() == 10 && bus.motors[0].take_feedback_fault() == 0,
        "faults must be attributed to their motor");
}

void flood_cannot_starve_other_bus() {
  Bus busy, other;
  other.inject(synthetic(6, 2000));
  check(fcntl(busy.master,F_SETFL,fcntl(busy.master,F_GETFL) | O_NONBLOCK) == 0, "nonblocking fixture writer");
  std::atomic<bool> stop{false}, finished{false};
  std::atomic<size_t> written{0};
  std::thread feeder([&] {
    const auto bytes = synthetic(192, 4000);
    size_t offset = 0;
    auto deadline = Clock::now() + std::chrono::seconds(2);
    while (!stop && Clock::now() < deadline) {
      auto sent = ::write(busy.master, bytes.data()+offset, bytes.size()-offset);
      if (sent > 0) { written += sent; offset = (offset+sent) % bytes.size(); }
      else std::this_thread::yield();
    }
    finished = true;
  });
  // A deadline in the producer keeps a failing implementation from hanging the test process.
  while (written < 8192 && !finished) std::this_thread::yield();
  bool queued = written >= 8192;
  busy.poll();
  other.poll();
  bool reached_other_while_flooding = !finished;
  stop = true;
  feeder.join();
  check(queued && reached_other_while_flooding, "one continuously readable port starved the other");
  check(count_latest(synthetic(6,2000),other)==6, "right bus failed to consume its independent burst");
}

int main(int argc, char** argv) {
  try {
    check(argc == 1 || argc == 3, "usage: serial_backlog_pty [left-rx.bin right-rx.bin]");
    if (argc == 3) burst(load(argv[1]),load(argv[2]));
    else burst(synthetic(180,3000),synthetic(90,9000));
    corrupt_and_fragmented();
    flood_cannot_starve_other_bus();
    std::cout << "Feedback burst, recovery, per-ID health and busy-port fairness PASS\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
