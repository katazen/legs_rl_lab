#include "armcontrol/motor_protocol.h"
#include <ament_index_cpp/get_package_share_directory.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <std_msgs/msg/string.hpp>
#include <yaml-cpp/yaml.h>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <fcntl.h>
#include <sstream>
#include <thread>
#include <vector>

namespace {
const std::string& diag_dir() {
  static const std::string path = std::string(std::getenv("HOME") ? std::getenv("HOME") : ".") + "/dual_leg_diag/";
  return path;
}
const std::string& diag_run_tag() {
  static const std::string tag = [] {
    const auto now = std::time(nullptr);
    char value[32];
    std::strftime(value, sizeof(value), "%Y%m%d_%H%M%S", std::localtime(&now));
    return std::string(value);
  }();
  return tag;
}
}

class ArmControlNode : public rclcpp::Node {
public:
  explicit ArmControlNode(const rclcpp::NodeOptions& options) : Node("armcontrol_node", options) {
    config_kps_ = declare_parameter<std::vector<double>>("kps", std::vector<double>(12, 8.0));
    config_kds_ = declare_parameter<std::vector<double>>("kds", std::vector<double>(12, 0.2));
    config_max_vel_ = declare_parameter<double>("max_vel", 0.0);
    enable_dual_leg_diag_ = declare_parameter<bool>("enable_dual_leg_diag", false);
    if (config_kps_.size() != 12 || config_kds_.size() != 12 || config_max_vel_ != 0)
      throw std::invalid_argument("需要 12 组 PD，max_vel 必须为 0");
    for (int i = 0; i < 12; ++i) {
      if (!std::isfinite(config_kps_[i]) || !std::isfinite(config_kds_[i]) ||
          config_kps_[i] < 0 || config_kps_[i] > 500 || config_kds_[i] < 0 || config_kds_[i] > 5)
        throw std::invalid_argument("PD 超出协议范围");
    }
    const auto file = declare_parameter<std::string>("motor_config_file",
      ament_index_cpp::get_package_share_directory("armcontrol") + "/config/motors.yaml");
    const auto cfg = YAML::LoadFile(file);
    if (cfg["models"].size() != 2 || !cfg["models"]["large"] || !cfg["models"]["small"] || cfg["joints"].size() != 12)
      throw std::invalid_argument("需要 large/small 两款自研电机和 12 个关节");
    left_arm_motors_ = std::make_unique<robot_motor::Motor[]>(6);
    right_arm_motors_ = std::make_unique<robot_motor::Motor[]>(6);
    const std::array<int, 6> ids{1, 2, 3, 4, 6, 7};
    for (int i = 0; i < 12; ++i) {
      const auto j = cfg["joints"][i];
      const auto name = std::string(i < 6 ? "L" : "R") + std::to_string(i % 6 + 1);
      const auto type = j["model"].as<std::string>();
      const auto limits = cfg["models"][type];
      direction_[i] = j["direction"].as<int>();
      const bool valid_type = (i % 6 == 5) ? (type == "small" || type == "large") : (type == "large");
      if (j["name"].as<std::string>() != name || !valid_type ||
          std::abs(direction_[i]) != 1 || j["slave_id"].as<int>() != ids[i % 6] ||
          j["master_id"].as<int>() != ids[i % 6] + 16)
        throw std::invalid_argument("关节顺序/型号/CAN ID/方向无效");
      robot_motor::Limits ranges{limits["position_range"].as<float>(),
        limits["velocity_range"].as<float>(), limits["effort_range"].as<float>()};
      if (!std::isfinite(ranges.position) || ranges.position <= 0 ||
          !std::isfinite(ranges.velocity) || ranges.velocity <= 0 ||
          !std::isfinite(ranges.effort) || ranges.effort <= 0)
        throw std::invalid_argument("协议范围必须为有限正数");
      auto& motor = i < 6 ? left_arm_motors_[i] : right_arm_motors_[i - 6];
      motor.configure(ids[i % 6], ids[i % 6] + 16, ranges);
    }
    if (declare_parameter<bool>("preflight_only", false)) {
      RCLCPP_INFO(get_logger(), "Motor configuration PASS; no ports, publishers or motor enable");
      return;
    }
    policy_gate_ = declare_parameter<bool>("policy_gate", false);
#ifdef USE_CAN_COMMUNICATION
    left_arm_mc_ = std::make_unique<robot_motor::MotorControl>(declare_parameter<std::string>("left_arm_can_name", "can2"));
    right_arm_mc_ = std::make_unique<robot_motor::MotorControl>(declare_parameter<std::string>("right_arm_can_name", "can1"));
    for (int i = 0; i < 6; ++i) {
      left_arm_mc_->addMotor(&left_arm_motors_[i]);
      right_arm_mc_->addMotor(&right_arm_motors_[i]);
    }
    if (!left_arm_mc_->init() || !right_arm_mc_->init()) throw std::runtime_error("CAN initialization failed");
#else
    left_device_ = declare_parameter<std::string>("left_arm_device", "/dev/ttyCANL");
    right_device_ = declare_parameter<std::string>("right_arm_device", "/dev/ttyCANR");
    if (!policy_gate_) open_serial();
#endif
    motors_err_pub_ = create_publisher<std_msgs::msg::String>("/motor_warn", 10);
    motor_health_pub_ = create_publisher<std_msgs::msg::Float64MultiArray>("/sysid_motor_health", 1);
    joint_state_pub_ = create_publisher<sensor_msgs::msg::JointState>("/joint_states", 10);
    left_joint_state_pub_ = create_publisher<sensor_msgs::msg::JointState>("/left_joint_states", 10);
    left_joint_max_state_pub_ = create_publisher<sensor_msgs::msg::JointState>("/left_joint_max_states", 10);
    if (policy_gate_) {
      marker_ = declare_parameter<std::string>("boot_rearm_marker", "");
      gate_pub_ = create_publisher<std_msgs::msg::String>("/motor_gate", 1);
      rearm_sub_ = create_subscription<std_msgs::msg::String>("/motor_rearm", 1,
        [this](const std_msgs::msg::String &msg) {
          std::lock_guard<std::mutex> lock(writeLocker_);
          if (gate_ == Gate::Fault && token_ == msg.data && stable() && unavailable().empty()) {
            try { begin_enable(true); }
            catch (const std::exception &e) { fault(e.what()); }
          }
        });
      imu_sub_ = create_subscription<sensor_msgs::msg::Imu>("/imu", rclcpp::SensorDataQoS().keep_last(1),
        [this](const sensor_msgs::msg::Imu &msg) {
          const auto &q = msg.orientation;
          const auto &w = msg.angular_velocity;
          const double norm = std::sqrt(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w);
          const double source_age = (this->now() - rclcpp::Time(msg.header.stamp)).seconds();
          const bool valid = std::isfinite(norm) && std::abs(norm - 1.0) <= 0.1 &&
            std::isfinite(w.x) && std::isfinite(w.y) && std::isfinite(w.z) &&
            source_age >= -0.02 && source_age <= kMaxAge;
          std::lock_guard<std::mutex> lock(writeLocker_);
          imu_at_ = valid ? Clock::now() : Instant{};
        });
      bool rearm = declare_parameter<bool>("require_rearm_on_start", false);
      if (!marker_.empty() && (access(marker_.c_str(), F_OK) == 0 || errno != ENOENT)) rearm = true;
      set_gate(rearm ? Gate::Fault : Gate::Waiting, rearm ? "await fresh operator rearm" : "query only");
    }
    dog_joint_pos_sub_ = create_subscription<std_msgs::msg::Float64MultiArray>("dog_joint_pos", rclcpp::QoS(1),
      std::bind(&ArmControlNode::joint_pos_dual_leg_callback, this, std::placeholders::_1, std::placeholders::_2));
    last_left_err_.fill(-1);
    last_right_err_.fill(-1);
    if (!policy_gate_) {
      for (int i = 0; i < 6; ++i) {
        left_arm_mc_->enable(left_arm_motors_[i]);
        right_arm_mc_->enable(right_arm_motors_[i]);
      }
      usleep(100000);
    }
    loop_thread_ = std::thread(&ArmControlNode::loop, this);
  }
  ~ArmControlNode() override {
    stop_ = true;
    if (loop_thread_.joinable()) loop_thread_.join();
    if (policy_gate_ && gate_ == Gate::Ready) hold_available_motors();
  }
private:
  using Clock = std::chrono::steady_clock;
  using Instant = Clock::time_point;
  enum class Gate { Waiting, Enabling, Ready, Fault };
  static constexpr double kMaxAge = 0.10;
  static double elapsed(Instant since) {
    return std::chrono::duration<double>(Clock::now() - since).count();
  }
  robot_motor::Motor &motor(int i) {
    return i < 6 ? left_arm_motors_[i] : right_arm_motors_[i - 6];
  }
  robot_motor::MotorControl &bus(int i) {
    return i < 6 ? *left_arm_mc_ : *right_arm_mc_;
  }
#ifndef USE_CAN_COMMUNICATION
  void open_serial() {
    auto left = std::make_unique<robot_motor::MotorControl>(std::make_shared<SerialPort>(left_device_, B921600, 0));
    auto right = std::make_unique<robot_motor::MotorControl>(std::make_shared<SerialPort>(right_device_, B921600, 0));
    for (int i = 0; i < 6; ++i) {
      left->addMotor(&left_arm_motors_[i]); right->addMotor(&right_arm_motors_[i]);
    }
    left_arm_mc_ = std::move(left);
    right_arm_mc_ = std::move(right);
  }
#endif
  const char *gate_name() const {
    switch (gate_) {
      case Gate::Waiting: return "WAITING";
      case Gate::Enabling: return "ENABLING";
      case Gate::Ready: return "READY";
      case Gate::Fault: return "FAULT";
    }
    return "FAULT";
  }
  void publish_gate() {
    std_msgs::msg::String message;
    message.data = std::string(gate_name()) + ":" + token_;
    gate_pub_->publish(message);
    published_at_ = Clock::now();
  }
  void set_gate(Gate next, const std::string &reason) {
    gate_ = next;
    state_at_ = Clock::now();
    token_ = std::to_string(getpid()) + "-" + std::to_string(state_at_.time_since_epoch().count());
    stable_since_ = {};
    last_target_at_ = {};
    RCLCPP_INFO(get_logger(), "[motor gate] %s: %s", gate_name(), reason.c_str());
    publish_gate();
  }
  std::string unavailable(bool require_enabled = false) {
    std::string missing;
    if (!left_arm_mc_ || !right_arm_mc_) missing += " USB-CAN";
    for (int i = 0; i < 12; ++i) {
      auto h = motor(i).feedback_health();
      // A later healthy frame in the same serial read must not hide a safety event.
      const int event = motor(i).take_feedback_fault();
      if (event != 0 || h[0] > kMaxAge || (h[1] != 1 && (require_enabled || h[1] != 0))) {
        missing += (i < 6 ? " L" : " R") + std::to_string(i % 6 + 1);
        if (event != 0) {
          stable_since_ = {};
          missing += event < 0 ? "(disabled)" : "(code " + std::to_string(event) + ")";
        }
      }
    }
    if (imu_at_ == Instant{} || elapsed(imu_at_) > kMaxAge) missing += " IMU";
    if (dog_joint_pos_sub_->get_publisher_count() != 1) missing += " policy-publisher";
    return missing;
  }
  bool stable() const {
    return stable_since_ != Instant{} && elapsed(stable_since_) >= 0.5;
  }
  // A latched fault can only be acknowledged after this generation's feedback stabilizes.
  void begin_enable(bool operator_rearm) {
    if (!marker_.empty()) {
      const int fd = open(marker_.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
      if (fd != -1) close(fd);
      else if (!(operator_rearm && errno == EEXIST)) {
        set_gate(Gate::Fault, "automatic arming already consumed or boot marker unavailable");
        return;
      }
    }
    set_gate(Gate::Enabling, "checking enabled feedback of all twelve motors");
    for (int i = 0; i < 12; ++i) {
      if (motor(i).GetErrCode() == 0) bus(i).request_enable(motor(i));
    }
  }
  void hold_measured(int i, double position) {
    bus(i).control_mit(motor(i), config_kps_[i], config_kds_[i], position, 0, 0);
  }
  // Replace the previous walking setpoint only on joints that can still be observed.
  // An unreachable joint is governed by its firmware watchdog.
  void hold_available_motors() {
    for (int i = 0; i < 12; ++i) {
      const auto h = motor(i).feedback_health();
      if (h[0] <= kMaxAge && h[1] == 1) {
        try { hold_measured(i, motor(i).Get_Position()); }
        catch (const std::exception &e) { RCLCPP_ERROR(get_logger(), "Fault hold: %s", e.what()); }
      }
    }
  }
  void fault(const std::string &reason) {
    const bool had_target = gate_ == Gate::Ready;
    set_gate(Gate::Fault, reason);
    if (had_target) hold_available_motors();
  }
  void update_gate() {
    const auto missing = unavailable(gate_ == Gate::Ready);
    if (gate_ == Gate::Waiting || gate_ == Gate::Fault) {
      if (!missing.empty()) {
        stable_since_ = {};
        RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 3000, "[%s] waiting for:%s", gate_name(), missing.c_str());
      } else if (stable_since_ == Instant{}) stable_since_ = Clock::now();
      else if (gate_ == Gate::Waiting && stable()) begin_enable(false);
    } else if (!missing.empty()) {
      fault("feedback lost/fault:" + missing);
    } else if (gate_ == Gate::Enabling) {
      if (elapsed(state_at_) > 2.0) {
        fault("enable acknowledgement timed out");
      } else if (elapsed(state_at_) > kMaxAge && unavailable(true).empty()) {
        // Every feedback sample postdates the enable request.
        for (int i = 0; i < 12; ++i) initial_hold_[i] = motor(i).Get_Position();
        for (int i = 0; i < 12; ++i) hold_measured(i, initial_hold_[i]);
        set_gate(Gate::Ready, "holding freshly measured pose");
        last_hold_at_ = Clock::now();
      }
    } else if (last_target_at_ != Instant{} && elapsed(last_target_at_) > 0.20) {
      fault("policy target heartbeat expired");
    } else if (last_target_at_ == Instant{} && elapsed(last_hold_at_) >= 0.02) {
      for (int i = 0; i < 12; ++i) hold_measured(i, initial_hold_[i]);
      last_hold_at_ = Clock::now();
    }
    if (elapsed(published_at_) >= 0.05) publish_gate();
  }
  void loop() {
    // Match the shared hardware order in motors.yaml.
    std::vector<std::string> names;
    for (int i = 0; i < 12; ++i) names.push_back(std::string(i < 6 ? "L" : "R") + std::to_string(i % 6 + 1));
    while (rclcpp::ok() && !stop_) {
      const auto wait_start = std::chrono::steady_clock::now();
      std::unique_lock<std::mutex> lock(writeLocker_);
      const auto refresh_start = std::chrono::steady_clock::now();
      const double loop_lock_wait_us = std::chrono::duration<double, std::micro>(refresh_start - wait_start).count();
#ifndef USE_CAN_COMMUNICATION
      if (policy_gate_ && !left_arm_mc_) {
        if (elapsed(last_reopen_) >= 1.0) {
          last_reopen_ = Clock::now();
          try { open_serial(); }
          catch (const std::exception &e) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 3000, "Waiting for USB-CAN: %s", e.what());
          }
        }
        if (!left_arm_mc_) {
          if (elapsed(published_at_) >= 0.05) publish_gate();
          lock.unlock();
          usleep(50000);
          continue;
        }
      }
#endif
      try {
        if (policy_gate_ && previous_poll_ != Instant{} && elapsed(previous_poll_) > kMaxAge) {
          stable_since_ = {};
          if (gate_ == Gate::Ready || gate_ == Gate::Enabling) fault("feedback poll timeout");
        }
        previous_poll_ = Clock::now();
        for (int i = 0; i < 6; ++i) {
          right_arm_mc_->refresh_motor_status(right_arm_motors_[i]);
          left_arm_mc_->refresh_motor_status(left_arm_motors_[i]);
        }
        if (policy_gate_) update_gate();
      } catch (const std::exception &e) {
        if (policy_gate_ && (gate_ == Gate::Ready || gate_ == Gate::Enabling)) fault(e.what());
        stable_since_ = {};
        if (policy_gate_ && elapsed(published_at_) >= 0.05) publish_gate();
        RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 3000, "Motor transport: %s", e.what());
#ifndef USE_CAN_COMMUNICATION
        if (policy_gate_) {
          left_arm_mc_.reset();
          right_arm_mc_.reset();
        }
#endif
        lock.unlock();
        usleep(50000);
        continue;
      }
      const double refresh_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - refresh_start).count();
      publish_dual_leg_joint_states(names);
      std::vector<std::pair<int, int>> left_errors, right_errors;
      for (int i = 0; i < 6; ++i) {
        left_errors.emplace_back(i + 1, left_arm_motors_[i].GetErrCode());
        right_errors.emplace_back(i + 1, right_arm_motors_[i].GetErrCode());
      }
      publishMotorErrors("left", left_errors);
      publishMotorErrors("Right", right_errors);
      if (enable_dual_leg_diag_) {
        static std::ofstream state_log = [] {
          std::ofstream f(diag_dir() + "dual_leg_state_" + diag_run_tag() + ".csv", std::ios::out | std::ios::trunc);
          f << "t_ns,loop_dt_ms,refresh_us,loop_lock_wait_us";
          for (int j = 0; j < 12; ++j) f << ",q" << j << ",v" << j << ",tau" << j << ",err" << j;
          f << "\n";
          return f;
        }();
        static std::chrono::steady_clock::time_point last_iter = std::chrono::steady_clock::now();
        const auto iter_now = std::chrono::steady_clock::now();
        const double loop_dt_ms = std::chrono::duration<double, std::milli>(iter_now - last_iter).count();
        last_iter = iter_now;
        static long state_rows = 0;  // 诊断CSV总行数上限, 满即停止写入(防长跑写满磁盘; 200Hz下~16min, ~90MB封顶)
        if (state_log.is_open() && state_rows < 200000) {
          state_log.precision(6);
          state_log << this->now().nanoseconds()
                    << "," << loop_dt_ms << "," << refresh_us << "," << loop_lock_wait_us;
          for (int j = 0; j < 12; ++j) {
            robot_motor::Motor & m = (j < 6) ? left_arm_motors_[j] : right_arm_motors_[j - 6];
            state_log << "," << m.Get_Position()
                      << "," << m.Get_Velocity()
                      << "," << m.Get_effort()
                      << "," << static_cast<unsigned>(m.GetErrCode());
          }
          state_log << "\n";
          if (++state_rows == 200000)
            RCLCPP_WARN(this->get_logger(), "dual_leg state 诊断CSV达20万行上限, 停止写入(防写满磁盘)");
        }
      }
      lock.unlock();
      usleep(4700);  // Preserve the existing feedback polling interval.
    }
  }
  void joint_pos_dual_leg_callback(const std_msgs::msg::Float64MultiArray::SharedPtr msg,
                                   const rclcpp::MessageInfo &info)
  {
    using steady_clock = std::chrono::steady_clock;
    const auto cb_enter = steady_clock::now();  // 诊断：回调进入时刻（用于计算到达间隔/频率）

    if (msg->data.size() != 12) {
      RCLCPP_WARN(this->get_logger(),
                  "joint_pos_dual_leg: invalid data size %zu (expect 12)",
                  msg->data.size());
      return;
    }

    if (!std::all_of(msg->data.begin(), msg->data.end(), [](double q) { return std::isfinite(q); })) {
      RCLCPP_WARN(this->get_logger(), "拒绝非有限电机位置目标");
      return;
    }
    for (int i = 0; i < 12; ++i) {
      const auto& motor = i < 6 ? left_arm_motors_[i] : right_arm_motors_[i - 6];
      if (std::abs(msg->data[i]) > motor.limits().position) {
        RCLCPP_WARN(get_logger(), "拒绝超出协议范围的关节目标 %d", i);
        return;
      }
    }
    for (int i = 0; i < 12; ++i) msg->data[i] *= direction_[i];
    const std::vector<double> vel_cmd(12, 0.0);
    double lock_wait_us = 0.0;
    double left_send_us = 0.0;
    double right_send_us = 0.0;
    try {
      const auto wait_lock_start = steady_clock::now();
      std::unique_lock<std::mutex> lock(writeLocker_);
      const auto lock_acquired = steady_clock::now();
      lock_wait_us = std::chrono::duration<double, std::micro>(lock_acquired - wait_lock_start).count();
      if (policy_gate_) {
        if (gate_ != Gate::Ready || msg->layout.dim.size() != 1 ||
            msg->layout.dim.front().label != token_) return;
        const auto &metadata = info.get_rmw_message_info();
        const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        if (metadata.source_timestamp != 0 &&
            (now_ns - metadata.source_timestamp > 200000000 || now_ns - metadata.source_timestamp < -20000000))
          return;
        if (!unavailable(true).empty()) { fault("feedback invalid before target"); return; }
        if (last_target_at_ == Instant{}) {
          for (int i = 0; i < 12; ++i) {
            if (std::abs(msg->data[i] - motor(i).Get_Position()) > 0.05) {
              fault("first target does not match measured pose");
              return;
            }
          }
          target_writer_ = metadata.publisher_gid;
        } else if (elapsed(last_target_at_) > 0.20 ||
                   std::memcmp(target_writer_.data, metadata.publisher_gid.data, RMW_GID_STORAGE_SIZE) != 0) {
          fault("policy restarted or target heartbeat expired");
          return;
        }
        last_target_at_ = Clock::now();
      }
      for (int i = 0; i < 6; ++i) {
        const double dq_l = std::clamp(vel_cmd[i],     -config_max_vel_, config_max_vel_);
        const double dq_r = std::clamp(vel_cmd[i + 6], -config_max_vel_, config_max_vel_);
        const auto t0 = steady_clock::now();
        left_arm_mc_->control_mit(left_arm_motors_[i],
                                  config_kps_[i], config_kds_[i],
                                  msg->data[i], dq_l, 0.0);
        const auto t1 = steady_clock::now();
        right_arm_mc_->control_mit(right_arm_motors_[i],
                                   config_kps_[i + 6], config_kds_[i + 6],
                                   msg->data[i + 6], dq_r, 0.0);
        const auto t2 = steady_clock::now();
        left_send_us  += std::chrono::duration<double, std::micro>(t1 - t0).count();
        right_send_us += std::chrono::duration<double, std::micro>(t2 - t1).count();
      }
    } catch (const std::exception &e) {
      if (policy_gate_) {
        std::lock_guard<std::mutex> lock(writeLocker_);
        if (gate_ != Gate::Fault) fault(e.what());
      }
      RCLCPP_WARN(this->get_logger(),
                  "joint_pos_dual_leg: control_mit exception: %s", e.what());
      return;
    }

    if (enable_dual_leg_diag_) {
      static std::ofstream cmd_log = [] {
        std::ofstream f(diag_dir() + "dual_leg_cmd_" + diag_run_tag() + ".csv", std::ios::out | std::ios::trunc);
        f << "t_ns,inter_arrival_ms,lock_wait_us,left_send_us,right_send_us";
        for (int i = 0; i < 12; ++i) f << ",q" << i;
        for (int i = 0; i < 12; ++i) f << ",dq" << i;
        f << "\n";
        return f;
      }();
      static steady_clock::time_point last_enter = cb_enter;
      const double gap_ms = std::chrono::duration<double, std::milli>(cb_enter - last_enter).count();
      last_enter = cb_enter;
      static long cmd_rows = 0;  // 诊断CSV总行数上限, 满即停止写入(防长跑写满磁盘; 250Hz下~13min, ~90MB封顶)
      if (cmd_log.is_open() && cmd_rows < 200000) {
        cmd_log.precision(6);
        cmd_log << this->now().nanoseconds()
                << "," << gap_ms << "," << lock_wait_us
                << "," << left_send_us << "," << right_send_us;
        for (int i = 0; i < 12; ++i) cmd_log << "," << msg->data[i];
        for (int i = 0; i < 12; ++i) cmd_log << "," << std::clamp(vel_cmd[i], -config_max_vel_, config_max_vel_);
        cmd_log << "\n";
        if (++cmd_rows == 200000)
          RCLCPP_WARN(this->get_logger(), "dual_leg cmd 诊断CSV达20万行上限, 停止写入(防写满磁盘)");
      }
    }

    if (enable_dual_leg_diag_) {
      RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
          "dual_leg cmd L[0..5]=%.3f,%.3f,%.3f,%.3f,%.3f,%.3f R[0..5]=%.3f,%.3f,%.3f,%.3f,%.3f,%.3f",
          msg->data[0], msg->data[1], msg->data[2], msg->data[3], msg->data[4], msg->data[5],
          msg->data[6], msg->data[7], msg->data[8], msg->data[9], msg->data[10], msg->data[11]);
    }
  }
  // Caller holds writeLocker_ throughout refresh and publication.
  void publish_dual_leg_joint_states(const std::vector<std::string> & joint_names)
  {
    std_msgs::msg::Float64MultiArray health;
    bool fresh = true;
    for (auto *motors : {left_arm_motors_.get(), right_arm_motors_.get()}) {
      for (int i = 0; i < 6; ++i) {
        const auto h = motors[i].feedback_health();
        fresh = fresh && h[0] <= kMaxAge;
        health.data.insert(health.data.end(), h.begin(), h.end());
      }
    }
    motor_health_pub_->publish(health);
    if (policy_gate_ && !fresh) return;
    auto joint_state_msg = sensor_msgs::msg::JointState();
    auto joint_max_state_msg = sensor_msgs::msg::JointState();
    joint_state_msg.header.frame_id = "dual_leg";
    joint_state_msg.header.stamp = this->now();
    joint_state_msg.name = joint_names;
    joint_state_msg.position.resize(12);
    joint_state_msg.velocity.reserve(12);
    joint_state_msg.effort.reserve(12);

    for (int i = 0; i < 6; ++i) {
      joint_state_msg.position[i]     = direction_[i]     * left_arm_motors_[i].Get_Position();
      joint_state_msg.position[i + 6] = direction_[i + 6] * right_arm_motors_[i].Get_Position();
    }
    joint_max_state_msg = joint_state_msg;
    joint_max_state_msg.effort.clear();

    for (int i = 0; i < 6; ++i) {
      joint_state_msg.velocity.push_back(direction_[i] * left_arm_motors_[i].Get_Velocity());
      const float tau_l = left_arm_motors_[i].Get_effort();   // 电机帧裸值
      joint_state_msg.effort.push_back(direction_[i] * tau_l);
      {
        std::lock_guard<std::mutex> lock(max_tau_mutex_);
        if (std::fabs(tau_l) > std::fabs(left_max_tau_[i])) {
          left_max_tau_[i] = tau_l;
        }
        joint_max_state_msg.effort.push_back(direction_[i] * left_max_tau_[i]);
      }
    }
    for (int i = 0; i < 6; ++i) {
      joint_state_msg.velocity.push_back(direction_[i + 6] * right_arm_motors_[i].Get_Velocity());
      const float tau_r = right_arm_motors_[i].Get_effort();  // 电机帧裸值
      joint_state_msg.effort.push_back(direction_[i + 6] * tau_r);
      {
        std::lock_guard<std::mutex> lock(max_tau_mutex_);
        if (std::fabs(tau_r) > std::fabs(right_max_tau_[i])) {
          right_max_tau_[i] = tau_r;
        }
        joint_max_state_msg.effort.push_back(direction_[i + 6] * right_max_tau_[i]);
      }
    }

    joint_state_pub_->publish(joint_state_msg);
    left_joint_state_pub_->publish(joint_state_msg);
    left_joint_max_state_pub_->publish(joint_max_state_msg);
  }
  void publishMotorErrors(const std::string& arm_name,
                          const std::vector<std::pair<int,int>>& id_errs) {
    if (!motors_err_pub_) return;

    const bool is_left = (arm_name == "left" || arm_name == "Left");
    std::vector<std::pair<int,int>> events;

    bool now_enabled_all = true;
    bool now_disabled_all = true;

    bool& last_enabled_all = is_left ? last_left_enabled_all_ : last_right_enabled_all_;
    bool& last_disabled_all = is_left ? last_left_disabled_all_ : last_right_disabled_all_;

    for (const auto& p : id_errs) {
      int motor_id = p.first;
      int now_code = p.second;
      int idx = motor_id - 1;
      if (idx < 0 || idx >= 6) continue;

      int& prev_code = is_left ? last_left_err_[idx] : last_right_err_[idx];

      if (prev_code == -1) {
        prev_code = now_code;
        if (now_code != 0) now_disabled_all = false;
        if (now_code != 1) now_enabled_all = false;
        continue;
      }

      bool prev_fault = (prev_code > 1);
      bool now_fault  = (now_code > 1);

      if (now_code != 0) now_disabled_all = false;
      if (now_code != 1) now_enabled_all = false;

      if ((!prev_fault && now_fault) ||                      // 新故障 0/1 -> >1
          (prev_fault && now_fault && now_code != prev_code) || // 故障码变化 >1 -> >1
          (prev_fault && !now_fault)) {                      // 故障清除 >1 -> 0/1
        events.emplace_back(motor_id, now_code);             // 清除时携带实际0或1
      }

      prev_code = now_code;
    }

    
    if (now_disabled_all && !last_disabled_all) {
      std::ostringstream oss;
      oss << "{\"master_or_slave\":\"slave\",\"arm\":\"" << (is_left ? "left" : "Right") << "\",\"errors\":[";
      for (size_t i = 0; i < id_errs.size(); ++i) {
        oss << "{\"id\":" << id_errs[i].first << ",\"err\":\"" << robot_motor::Motor::error_code_to_string(id_errs[i].second) << "\"}";
        if (i + 1 < id_errs.size()) oss << ",";
      }
      oss << "]}";

      std_msgs::msg::String msg;
      msg.data = oss.str();
      motors_err_pub_->publish(msg);

      RCLCPP_INFO(this->get_logger(), "Arm %s all motors disabled", is_left ? "left" : "right");

      last_disabled_all = true;
      last_enabled_all = false;
      return;
    }

    if (now_enabled_all && !last_enabled_all) {
      std::ostringstream oss;
      oss << "{\"master_or_slave\":\"slave\",\"arm\":\"" << (is_left ? "left" : "Right") << "\",\"errors\":[";
      for (size_t i = 0; i < id_errs.size(); ++i) {
        oss << "{\"id\":" << id_errs[i].first << ",\"err\":\"" << robot_motor::Motor::error_code_to_string(id_errs[i].second) << "\"}";
        if (i + 1 < id_errs.size()) oss << ",";
      }
      oss << "]}";

      std_msgs::msg::String msg;
      msg.data = oss.str();
      motors_err_pub_->publish(msg);

      RCLCPP_INFO(this->get_logger(), "Arm %s all motors enabled", is_left ? "left" : "right");

      last_disabled_all = false;
      last_enabled_all = true;
      return;
    }

    last_disabled_all = now_disabled_all;
    last_enabled_all = now_enabled_all;

    if (events.empty()) return;

    std::ostringstream oss;
    oss << "{\"master_or_slave\":\"slave\",\"arm\":\"" << (is_left ? "left" : "Right") << "\",\"errors\":[";
    for (size_t i = 0; i < events.size(); ++i) {
      if((events[i].second >1 && events[i].second < 7) || events[i].second > 14) events[i].second = 99; // 将电机错误码 2-6 和大于14的码统一为99，方便前端显示
      oss << "{\"id\":" << events[i].first << ",\"err\":\"" << robot_motor::Motor::error_code_to_string(events[i].second) << "\"}";
      if (i + 1 < events.size()) oss << ",";
    }
    oss << "]}";


    std_msgs::msg::String msg;
    msg.data = oss.str();
    motors_err_pub_->publish(msg);
  }

  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr dog_joint_pos_sub_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr motor_health_pub_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joint_state_pub_, left_joint_state_pub_, left_joint_max_state_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr motors_err_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr gate_pub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr rearm_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  bool policy_gate_ = false;
  Gate gate_ = Gate::Waiting;
  std::string marker_, token_, left_device_, right_device_;
  Instant imu_at_{}, state_at_{}, published_at_{}, stable_since_{}, last_target_at_{}, last_hold_at_{},
          previous_poll_{}, last_reopen_{};
  std::array<double, 12> initial_hold_{};
  rmw_gid_t target_writer_{};
  // Motors outlive transport callbacks: controllers are destroyed first.
  std::unique_ptr<robot_motor::Motor[]> left_arm_motors_, right_arm_motors_;
  std::unique_ptr<robot_motor::MotorControl> left_arm_mc_, right_arm_mc_;
  std::array<double, 12> direction_{};
  std::vector<double> config_kps_, config_kds_;
  double config_max_vel_ = 0;
  bool enable_dual_leg_diag_ = false;
  std::array<int, 6> last_left_err_{}, last_right_err_{};
  bool last_left_enabled_all_ = false, last_left_disabled_all_ = false;
  bool last_right_enabled_all_ = false, last_right_disabled_all_ = false;
  std::mutex writeLocker_, max_tau_mutex_;
  std::vector<float> left_max_tau_ = std::vector<float>(6, 0), right_max_tau_ = std::vector<float>(6, 0);
  std::atomic<bool> stop_{false};
  std::thread loop_thread_;
};

int main(int argc, char* argv[]) {
  rclcpp::init(argc, argv);
  try {
    rclcpp::NodeOptions options;
    bool explicit_params = false;
    for (int i = 1; i < argc; ++i) if (std::strcmp(argv[i], "--params-file") == 0) explicit_params = true;
    if (!explicit_params) {
      const auto file = ament_index_cpp::get_package_share_directory("armcontrol") + "/config/arm_control_node.yaml";
      options.arguments({"--ros-args", "--params-file", file});
    }
    auto node = std::make_shared<ArmControlNode>(options);
    if (!node->get_parameter("preflight_only").as_bool()) rclcpp::spin(node);
    node.reset();
    rclcpp::shutdown();
    return 0;
  } catch (const std::exception& error) {
    RCLCPP_ERROR(rclcpp::get_logger("armcontrol_node"), "%s", error.what());
    rclcpp::shutdown();
    return 1;
  }
}
