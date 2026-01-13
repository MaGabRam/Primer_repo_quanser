#!/usr/bin/env python3
import math
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient

from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import FollowWaypoints


def quaternion_from_yaw(yaw_rad: float):
    """
    Convierte yaw (rotación en Z) a quaternion (x,y,z,w).
    Roll=Pitch=0, solo yaw.
    """
    return (
        0.0,
        0.0,
        math.sin(yaw_rad / 2.0),
        math.cos(yaw_rad / 2.0),
    )


class AutoMappingWaypoints(Node):
    """
    Envía una lista de waypoints (x,y,yaw_deg) al action server de Nav2: /follow_waypoints.
    Mientras el QCar recorre los waypoints, SLAM construye /map (opción A: automapeo).
    """

    def __init__(self):
        super().__init__('auto_mapping_waypoints')

        # Nav2 FollowWaypoints action server suele estar en /follow_waypoints
        self.client = ActionClient(self, FollowWaypoints, 'follow_waypoints')

        # Parámetros
        # Formato: "x,y,yaw; x,y,yaw; ..."
        self.declare_parameter(
            'waypoints',
            "0,0,0; 2,0,0; 2,2,90; 0,2,180"
        )
        self.declare_parameter('frame_id', 'map')

    def _pose(self, x: float, y: float, yaw_deg: float, frame_id: str) -> PoseStamped:
        yaw = math.radians(float(yaw_deg))
        qx, qy, qz, qw = quaternion_from_yaw(yaw)

        ps = PoseStamped()
        ps.header.frame_id = frame_id
        ps.header.stamp = self.get_clock().now().to_msg()

        ps.pose.position.x = float(x)
        ps.pose.position.y = float(y)

        ps.pose.orientation.x = qx
        ps.pose.orientation.y = qy
        ps.pose.orientation.z = qz
        ps.pose.orientation.w = qw
        return ps

    def _parse_waypoints(self, raw: str):
        """
        Parsea: "x,y,yaw; x,y,yaw; ..."
        Devuelve lista de tuplas (x,y,yaw_deg).
        """
        pts = []
        for item in raw.split(';'):
            item = item.strip()
            if not item:
                continue
            parts = [p.strip() for p in item.split(',')]
            if len(parts) != 3:
                raise ValueError(f"Waypoint inválido '{item}'. Formato esperado: x,y,yaw")
            x, y, yaw = parts
            pts.append((float(x), float(y), float(yaw)))
        return pts

    def run(self) -> int:
        frame_id = self.get_parameter('frame_id').get_parameter_value().string_value
        raw = self.get_parameter('waypoints').get_parameter_value().string_value

        try:
            pts = self._parse_waypoints(raw)
        except Exception as e:
            self.get_logger().error(f"Error parseando waypoints: {e}")
            return 2

        if len(pts) < 2:
            self.get_logger().error("Necesitas al menos 2 waypoints.")
            return 2

        goal = FollowWaypoints.Goal()
        goal.poses = [self._pose(x, y, yaw, frame_id) for x, y, yaw in pts]

        self.get_logger().info("Esperando action server 'follow_waypoints'...")
        if not self.client.wait_for_server(timeout_sec=10.0):
            self.get_logger().error("No aparece el action server 'follow_waypoints'. ¿Nav2 está corriendo?")
            return 3

        self.get_logger().info(f"Enviando {len(goal.poses)} waypoints para automapeo...")
        send_future = self.client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send_future)

        goal_handle = send_future.result()
        if goal_handle is None or not goal_handle.accepted:
            self.get_logger().error("Waypoints rechazados por Nav2.")
            return 1

        self.get_logger().info("Waypoints aceptados. Mapeando...")
        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)

        result = result_future.result()
        status = getattr(result, 'status', None)
        self.get_logger().info(f"Terminado. Status={status}")
        return 0


def main():
    rclpy.init()
    node = AutoMappingWaypoints()
    try:
        rc = node.run()
    except KeyboardInterrupt:
        rc = 0
    finally:
        node.destroy_node()
        rclpy.shutdown()
    raise SystemExit(rc)


if __name__ == '__main__':
    main()
