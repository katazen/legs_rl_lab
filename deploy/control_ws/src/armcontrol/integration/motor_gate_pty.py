"""Exercise the installed driver, isolated ROS graph, and two virtual USB-CAN buses."""
import os
import pty
import select
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

# This test never opens real serial ports or joins the robot's ROS graph.
os.environ["ROS_DOMAIN_ID"] = str(120 + os.getpid() % 60)
os.environ["ROS_LOCALHOST_ONLY"] = "1"
import rclpy
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float64MultiArray, MultiArrayDimension, String

IDS = (1, 2, 3, 4, 6, 7)


class FakeBus:
    def __init__(self):
        self.master, self.slave = pty.openpty()
        self.device = os.ttyname(self.slave)
        self.online = set()
        self.fail_enable = set()
        self.enabled = set()
        self.enable_requests = []
        self.targets = []
        self.query_count = 0
        self.burst_fault_on = None
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.respond)
        self.thread.start()

    def respond(self):
        buffer = bytearray()
        while not self.done.is_set():
            if not select.select([self.master], [], [], 0.01)[0]:
                continue
            buffer.extend(os.read(self.master, 4096))
            while len(buffer) >= 30:
                frame = bytes(buffer[:30])
                del buffer[:30]
                assert frame[:2] == b'\x55\xaa', frame.hex()
                dest, = struct.unpack_from('<I', frame, 13)
                data = frame[21:29]
                if dest == 0x7ff:
                    motor = data[0]
                    self.query_count += 1
                else:
                    motor = dest
                    if data == b'\xff'*7 + b'\xfc':
                        self.enable_requests.append(motor)
                        if motor in self.online and motor not in self.fail_enable:
                            self.enabled.add(motor)
                    else:
                        self.targets.append((motor, int.from_bytes(data[:2], 'big')))
                if motor in self.online:
                    qbits = self.position_bits(motor)
                    reply = bytes([(16 if motor in self.enabled else 0) + motor,
                                   qbits >> 8, qbits & 0xff, 0x7f, 0xf7, 0xff, 30, 31])
                    normal = struct.pack('<BBB I 8s B', 0xaa, 0x11, 8, motor + 16, reply, 0x55)
                    if dest == 0x7ff and self.burst_fault_on == motor:
                        self.burst_fault_on = None
                        assert motor in self.enabled
                        overload = bytes([0xe0 | motor]) + reply[1:]
                        fault = struct.pack('<BBB I 8s B', 0xaa, 0xee, 8, motor + 16, overload, 0x55)
                        # One PTY write delivers enabled → overload → enabled to the batch receiver.
                        normal = normal + fault + normal
                    written = os.write(self.master, normal)
                    assert written == len(normal)

    @staticmethod
    def position_bits(motor):
        return 34000 + 300 * motor

    def close(self):
        self.done.set()
        self.thread.join()
        os.close(self.slave)
        os.close(self.master)


def main():
    binary, config = sys.argv[1:3]
    left, right = FakeBus(), FakeBus()
    buses = (left, right)
    rclpy.init()
    n = rclpy.create_node('test_motor_gate')
    imu = n.create_publisher(Imu, '/imu', 1)
    cmd = n.create_publisher(Float64MultiArray, '/dog_joint_pos', 1)
    ack = n.create_publisher(String, '/motor_rearm', 1)
    status, joints = [], []
    n.create_subscription(String, '/motor_gate', lambda m: status.append(m.data), 1)
    n.create_subscription(JointState, '/left_joint_states', lambda m: joints.append(m), 1)
    orientation = Imu()
    orientation.orientation.w = 1.0
    with tempfile.TemporaryDirectory() as tmp:
        marker = Path(tmp)/'armed'
        left_path = Path(tmp)/'ttyCANL'
        right_path = Path(tmp)/'ttyCANR'
        child = None

        def start():
            return subprocess.Popen([binary, '--ros-args', '--params-file', config,
                                     '-p', 'policy_gate:=true', '-p', 'boot_rearm_marker:='+str(marker),
                                     '-p', 'left_arm_device:='+str(left_path), '-p', 'right_arm_device:='+str(right_path)])

        def spin(seconds, predicate=None, send_imu=True):
            end = time.monotonic() + seconds
            while time.monotonic() < end:
                assert child.poll() is None, child.returncode
                if send_imu:
                    orientation.header.stamp = n.get_clock().now().to_msg()
                    imu.publish(orientation)
                rclpy.spin_once(n, timeout_sec=0.01)
                if predicate and predicate():
                    return
                time.sleep(0.002)
            if predicate:
                raise AssertionError(f'condition timed out, last gate {status[-1:]}')

        def at(state):
            return bool(status and status[-1].split(':')[0] == state)

        def emit(token, goal):
            m = Float64MultiArray()
            m.layout.dim = [MultiArrayDimension(label=token, size=12, stride=12)]
            m.data = goal
            cmd.publish(m)

        def stop():
            child.send_signal(signal.SIGINT)
            assert child.wait(timeout=3) == 0

        try:
            child = start()
            spin(4, lambda: at('WAITING'))
            assert not marker.exists()
            left_path.symlink_to(left.device)
            right_path.symlink_to(right.device)
            spin(4, lambda: at('WAITING') and left.query_count > 12)
            spin(.65)
            assert not marker.exists() and not joints
            assert all(not b.enable_requests and not b.targets for b in buses)
            # Eleven responders are insufficient. A partial response cannot seed a JointState.
            left.online.update(IDS)
            right.online.update(IDS[:-1])
            spin(.70)
            assert not marker.exists() and not joints
            # All motors are visible, still no arming with a stale IMU.
            spin(.25, send_imu=False)
            right.online.add(IDS[-1])
            spin(.7, send_imu=False)
            assert not marker.exists() and all(not b.enable_requests and not b.targets for b in buses)
            spin(.20)
            assert not marker.exists()
            spin(3, lambda: at('READY') and len(joints) > 0)
            assert marker.exists()
            assert all(set(b.enable_requests) == set(IDS) for b in buses)
            # First wire setpoint in motor frame is the measured angle at takeover.
            assert all(abs(bits - b.position_bits(motor)) <= 1 for b in buses for motor, bits in b.targets)
            # No accepted policy targets yet, so a target-heartbeat timeout cannot cause this fault.
            pre_fault_token = status[-1].split(':')[1]
            left.burst_fault_on = 4
            spin(.45, lambda: at('FAULT'))
            assert left.burst_fault_on is None
            fault_token = status[-1].split(':')[1]
            assert fault_token != pre_fault_token
            spin(.7)
            ack.publish(String(data=pre_fault_token))
            spin(.1)
            assert at('FAULT'), 'transient overload must stay latched despite restored telemetry'
            ack.publish(String(data=fault_token))
            spin(2, lambda: at('READY'))
            token = status[-1].split(':')[1]
            assert token not in (pre_fault_token, fault_token)
            emit('another-generation', [0.0] * 12)
            spin(.1)
            assert at('READY')
            assert all(abs(bits - b.position_bits(motor)) <= 1 for b in buses for motor, bits in b.targets)
            measured = list(joints[-1].position)
            emit(token, measured)
            spin(.03)
            walk = [q + .16 for q in measured]
            emit(token, walk)
            spin(.045)
            assert any(abs(bits-b.position_bits(motor)) > 100 for b in buses for motor,bits in b.targets)
            # A command gap expires; the reachable motors get a single measured hold.
            spin(.5, lambda: at('FAULT'))
            spin(.05)
            for b in buses:
                last = dict(b.targets)
                assert all(abs(last[m] - b.position_bits(m)) <= 1 for m in IDS)
            old_fault = status[-1].split(':')[1]
            left.online.remove(4)
            spin(.20)
            counts = [len(b.targets) for b in buses]
            ack.publish(String(data=old_fault))
            emit(token, walk)
            left.online.add(4)
            spin(.9)
            assert at('FAULT') and counts == [len(b.targets) for b in buses]
            ack.publish(String(data=old_fault))
            spin(2, lambda: at('READY'))
            next_token = status[-1].split(':')[1]
            assert token != next_token
            emit(token, walk)
            spin(.05)
            assert at('READY')
            # Power loss on one actuator cancels commands on the other eleven as well.
            emit(next_token, measured)
            spin(.02)
            left.online.remove(4)
            spin(.5, lambda: at('FAULT'))
            left.online.add(4)
            spin(.7)
            assert at('FAULT')
            ack.publish(String(data=status[-1].split(':')[1]))
            spin(2, lambda: at('READY'))
            # IMU loss also revokes the armed generation, even without a command.
            spin(.50, lambda: at('FAULT'), send_imu=False)
            stop()
            status.clear()
            counts = [len(b.targets) for b in buses]
            child = start()
            spin(4, lambda: at('FAULT'))
            spin(.75)
            assert counts == [len(b.targets) for b in buses], 'duplicate auto-arm after process restart'
            # Boot marker + stale acknowledgement cannot arm the rebooted process.
            ack.publish(String(data=old_fault))
            spin(.1)
            assert at('FAULT')
            # A motor answering queries but never acknowledging enable must never receive MIT.
            right.enabled.discard(7)
            right.fail_enable.add(7)
            ack.publish(String(data=status[-1].split(':')[1]))
            spin(2, lambda: at('ENABLING'))
            spin(3, lambda: at('FAULT'))
            assert counts == [len(b.targets) for b in buses]
            stop()
            print('Motor startup, transient overload, measured takeover, timeout, rearm, partial enable and restart PASS')
        finally:
            if child is not None and child.poll() is None:
                stop()
            for b in buses:
                b.close()
            n.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
