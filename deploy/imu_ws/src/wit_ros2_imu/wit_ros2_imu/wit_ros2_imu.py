import time
import math
import serial
import struct
import numpy as np
import threading
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu

key = 0
buff = {}
angularVelocity = [0, 0, 0]
acceleration = [0, 0, 0]
angle_degree = [0, 0, 0]
last_gyro_time = None


# 定义IMU驱动节点类
def hex_to_short(raw_data):
    return list(struct.unpack("hhhh", bytearray(raw_data)))


def check_sum(list_data, check_data):
    return sum(list_data) & 0xff == check_data


def handle_serial_data(raw_data):
    global buff, key, angle_degree, acceleration, angularVelocity, last_gyro_time
    angle_flag = False
    buff[key] = raw_data

    key += 1
    if buff[0] != 0x55:
        key = 0
        return
    # According to the judgment of the data length bit, the corresponding length data can be obtained
    if key < 11:
        return
    else:
        data_buff = list(buff.values())  # Get dictionary ownership value
        if buff[1] == 0x51:
            if check_sum(data_buff[0:10], data_buff[10]):
                acceleration = [hex_to_short(data_buff[2:10])[i] / 32768.0 * 16 * 9.8 for i in range(0, 3)]
            else:
                print('0x51 Check failure')

        elif buff[1] == 0x52:
            if check_sum(data_buff[0:10], data_buff[10]):
                angularVelocity = [hex_to_short(data_buff[2:10])[i] / 32768.0 * 2000 * math.pi / 180 for i in
                                   range(0, 3)]
                last_gyro_time = time.monotonic()

            else:
                print('0x52 Check failure')

        elif buff[1] == 0x53:
            if check_sum(data_buff[0:10], data_buff[10]):
                angle_degree = [hex_to_short(data_buff[2:10])[i] / 32768.0 * 180 for i in range(0, 3)]
                # 不给旧角速度重新盖时间戳；接管和掉线判断依赖真实的新反馈。
                angle_flag = last_gyro_time is not None and time.monotonic() - last_gyro_time < 0.1
                last_gyro_time = None
            else:
                print('0x53 Check failure')
        else:
            buff = {}
            key = 0

        buff = {}
        key = 0
        return angle_flag

def get_quaternion_from_euler(roll, pitch, yaw):
    """
    Convert an Euler angle to a quaternion.

    Input
      :param roll: The roll (rotation around x-axis) angle in radians.
      :param pitch: The pitch (rotation around y-axis) angle in radians.
      :param yaw: The yaw (rotation around z-axis) angle in radians.

    Output
      :return qx, qy, qz, qw: The orientation in quaternion [x,y,z,w] format
    """
    qx = np.sin(roll / 2) * np.cos(pitch / 2) * np.cos(yaw / 2) - np.cos(roll / 2) * np.sin(pitch / 2) * np.sin(
        yaw / 2)
    qy = np.cos(roll / 2) * np.sin(pitch / 2) * np.cos(yaw / 2) + np.sin(roll / 2) * np.cos(pitch / 2) * np.sin(
        yaw / 2)
    qz = np.cos(roll / 2) * np.cos(pitch / 2) * np.sin(yaw / 2) - np.sin(roll / 2) * np.sin(pitch / 2) * np.cos(
        yaw / 2)
    qw = np.cos(roll / 2) * np.cos(pitch / 2) * np.cos(yaw / 2) + np.sin(roll / 2) * np.sin(pitch / 2) * np.sin(
        yaw / 2)

    return [qx, qy, qz, qw]


class IMUDriverNode(Node):
    def __init__(self, port_name=None):
        super().__init__('imu_driver_node')

        # 初始化IMU消息
        self.imu_msg = Imu()
        self.imu_msg.header.frame_id = 'imu_link'

        # 创建IMU数据发布器
        self.imu_pub = self.create_publisher(Imu, 'imu', 10)
        self.port = self.declare_parameter('port', port_name or '/dev/tty_imu').value
        self.baud = self.declare_parameter('baud', 115200).value
        self.stop_event = threading.Event()

        # 启动IMU驱动线程
        self.driver_thread = threading.Thread(target=self.driver_loop, args=(self.port,))
        self.driver_thread.start()

    def driver_loop(self, port_name):
        global key, buff, last_gyro_time, acceleration
        last_warning = -math.inf
        while rclpy.ok() and not self.stop_event.is_set():
            try:
                with serial.Serial(port=port_name, baudrate=self.baud, timeout=0.1) as stream:
                    stream.reset_input_buffer()
                    key, buff, last_gyro_time = 0, {}, None
                    acceleration = [0, 0, 0]
                    self.get_logger().info(f"IMU 已连接 {port_name}")
                    while rclpy.ok() and not self.stop_event.is_set():
                        for byte in stream.read(stream.in_waiting or 1):
                            if handle_serial_data(byte):
                                self.imu_data()
            except (OSError, serial.SerialException) as exc:
                now = time.monotonic()
                if now - last_warning >= 5:
                    self.get_logger().warning(f"等待 IMU 串口 {port_name}：{exc}")
                    last_warning = now
                self.stop_event.wait(1.0)

    def imu_data(self):
        # acceleration / angularVelocity 已在 handle_serial_data 中换算为 m/s² 和 rad/s,
        # 这里直接使用,不能再乘一次比例(否则会被重复换算导致数值严重偏小、单位错误)。
        accel_x, accel_y, accel_z = float(acceleration[0]), float(acceleration[1]), float(acceleration[2])
        gyro_x, gyro_y, gyro_z = float(angularVelocity[0]), float(angularVelocity[1]), float(angularVelocity[2])

        # 更新IMU消息
        self.imu_msg.header.stamp = self.get_clock().now().to_msg()
        self.imu_msg.linear_acceleration.x = accel_x
        self.imu_msg.linear_acceleration.y = accel_y
        self.imu_msg.linear_acceleration.z = accel_z
        self.imu_msg.angular_velocity.x = gyro_x
        self.imu_msg.angular_velocity.y = gyro_y
        self.imu_msg.angular_velocity.z = gyro_z

        angle_radian = [angle_degree[i] * math.pi / 180 for i in range(3)]

        qua = get_quaternion_from_euler(angle_radian[0], angle_radian[1], angle_radian[2])

        self.imu_msg.orientation.x = float(qua[0])
        self.imu_msg.orientation.y = float(qua[1])
        self.imu_msg.orientation.z = float(qua[2])
        self.imu_msg.orientation.w = float(qua[3])
        self.imu_pub.publish(self.imu_msg)


def main():
    # 初始化ROS 2节点
    rclpy.init()
    node = IMUDriverNode()

    # 运行ROS 2节点
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.stop_event.set()
        node.driver_thread.join()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
