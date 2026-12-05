#ifndef SERIAL_PORT_H
#define SERIAL_PORT_H

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/select.h>
#include <termios.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <memory>
#include <string>
#include <mutex>
#include <stdexcept>

class SerialPort
{
public:
  using SharedPtr = std::shared_ptr<SerialPort>;

  SerialPort(std::string port, speed_t baudrate, int timeout_ms = 2)
  {
    set_timeout(timeout_ms);
    Init(port, baudrate);
  }

  ~SerialPort()
  {
    close(fd_);
  }

  ssize_t send(const uint8_t* data, size_t len)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    ssize_t ret = ::write(fd_, data, len);
    return ret;
  }

  ssize_t recv(uint8_t* data, size_t len)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    fd_set readable;
    FD_ZERO(&readable);
    FD_SET(fd_, &readable);
    auto timeout = timeout_;
    const int ready = select(fd_ + 1, &readable, nullptr, nullptr, &timeout);
    if (ready < 0 && errno == EINTR) return 0;
    if (ready <= 0) return ready;
    // VMIN=0, VTIME=0: read the available bytes, without waiting to fill len.
    const ssize_t count = ::read(fd_, data, len);
    if (count < 0 && (errno == EINTR || errno == EAGAIN)) return 0;
    return count;
  }

  void set_timeout(int timeout_ms)
  {
    timeout_.tv_sec = timeout_ms / 1000;
    timeout_.tv_usec = (timeout_ms % 1000) * 1000;
  }

private:
  void Init(std::string port, speed_t baudrate)
  {
    fd_ = open(port.c_str(), O_RDWR | O_NOCTTY);
    if (fd_ < 0)
    {
      printf("Open serial port %s failed\n", port.c_str());
      throw std::runtime_error("Unable to open USB-CAN serial port: " + port);
    }

    struct termios option;
    memset(&option, 0, sizeof(option));
    if (tcgetattr(fd_, &option) < 0) { close(fd_); throw std::runtime_error("tcgetattr failed"); }

    option.c_oflag = 0;
    option.c_lflag = 0;
    option.c_iflag = 0;

    cfsetispeed(&option, baudrate);
    cfsetospeed(&option, baudrate);

    option.c_cflag &= ~CSIZE;
    option.c_cflag |= CS8; // 8
    option.c_cflag &= ~PARENB; // no parity
    option.c_iflag &= ~INPCK; // no parity
    option.c_cflag &= ~CSTOPB; // 1 stop bit

    option.c_cc[VTIME] = 0;
    option.c_cc[VMIN] = 0;
    option.c_lflag |= CBAUDEX;

    tcflush(fd_, TCIFLUSH);
    if (tcsetattr(fd_, TCSANOW, &option) < 0) { close(fd_); throw std::runtime_error("tcsetattr failed"); }
  }

  int fd_;
  timeval timeout_;

  std::mutex mutex_;
};

#endif // SERIAL_PORT_H
