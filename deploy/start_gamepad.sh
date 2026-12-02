#!/usr/bin/env bash
set -e
source /opt/ros/humble/setup.bash

# KP20 的系统映射遗漏右摇杆，并把 a2/a3 误作扳机；只修正此设备 GUID。
export SDL_GAMECONTROLLERCONFIG="${SDL_GAMECONTROLLERCONFIG:+${SDL_GAMECONTROLLERCONFIG}$'\n'}03000000bc2000002851000011010000,BEITONG BTP-KP20 BFM,a:b0,b:b1,x:b3,y:b4,back:b10,guide:b12,start:b11,leftstick:b13,rightstick:b14,leftshoulder:b6,rightshoulder:b7,dpup:h0.1,dpdown:h0.4,dpleft:h0.8,dpright:h0.2,leftx:a0,lefty:a1,rightx:a2,righty:a3,lefttrigger:a4,righttrigger:a5,platform:Linux,"
exec ros2 run joy game_controller_node --ros-args -p autorepeat_rate:=20.0 -r joy:=/gamepad
