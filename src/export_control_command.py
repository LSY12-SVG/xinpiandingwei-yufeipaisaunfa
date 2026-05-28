"""
TS-FlyAlign - Control Interface
输出JSON格式的控制命令
"""

import json
import numpy as np
import os
from datetime import datetime


class ControlCommand:
    """
    控制命令类
    输出标准化的JSON格式控制命令
    """

    def __init__(self):
        self.timestamp = datetime.now().strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]
        self.command_type = None
        self.data = {}

    def to_json(self, indent=None):
        """转换为JSON字符串"""
        return json.dumps({
            'timestamp': self.timestamp,
            'command': self.command_type,
            'data': self.data
        }, indent=indent)

    @staticmethod
    def from_json(json_str):
        """从JSON字符串解析"""
        obj = ControlCommand()
        d = json.loads(json_str)
        obj.timestamp = d.get('timestamp', datetime.now().strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3])
        obj.command_type = d.get('command')
        obj.data = d.get('data', {})
        return obj


class AlignmentCommand(ControlCommand):
    """视觉对准命令"""

    def __init__(self, dx, dy, dtheta, confidence=1.0,
                 detection_rate=100.0, quality_score=1.0,
                 subset_info=None):
        super().__init__()
        self.command_type = "ALIGN"
        self.data = {
            'dx_mm': round(dx, 4),
            'dy_mm': round(dy, 4),
            'dtheta_deg': round(dtheta, 4),
            'correction': {
                'dx': round(dx, 4),
                'dy': round(dy, 4),
                'dtheta': round(dtheta, 4)
            },
            'quality': {
                'confidence': round(confidence, 4),
                'detection_rate': round(detection_rate, 2),
                'quality_score': round(quality_score, 4)
            }
        }
        if subset_info:
            self.data['subset_info'] = subset_info


class CompensationCommand(ControlCommand):
    """飞拍补偿命令"""

    def __init__(self, dx_vision, dy_vision, vx, vy,
                 t_exp=2.0, t_trigger=1.0, t_process=50.0, t_comm=5.0,
                 uncertainty_params=None):
        super().__init__()
        self.command_type = "COMPENSATE"

        # 计算补偿量
        t_delay = t_trigger + t_process + t_comm
        t_center = t_exp / 2 + t_delay

        dx_compensation = vx * t_center / 1000
        dy_compensation = vy * t_center / 1000

        dx_final = dx_vision + dx_compensation
        dy_final = dy_vision + dy_compensation

        self.data = {
            'vision_measurement': {
                'dx_raw': round(dx_vision, 4),
                'dy_raw': round(dy_vision, 4)
            },
            'platform_velocity': {
                'vx': round(vx, 2),
                'vy': round(vy, 2)
            },
            'timing': {
                't_exp_ms': t_exp,
                't_trigger_ms': t_trigger,
                't_process_ms': t_process,
                't_comm_ms': t_comm,
                't_delay_ms': round(t_delay, 2),
                't_center_ms': round(t_center, 2)
            },
            'compensation': {
                'dx_comp': round(dx_compensation, 4),
                'dy_comp': round(dy_compensation, 4),
                'dx_final': round(dx_final, 4),
                'dy_final': round(dy_final, 4)
            }
        }

        if uncertainty_params:
            self.data['uncertainty'] = uncertainty_params


class StatusCommand(ControlCommand):
    """状态查询命令"""

    def __init__(self, status, message="", metrics=None):
        super().__init__()
        self.command_type = "STATUS"
        self.data = {
            'status': status,
            'message': message,
            'metrics': metrics or {}
        }


class ErrorCommand(ControlCommand):
    """错误报告命令"""

    def __init__(self, error_code, error_message, details=None):
        super().__init__()
        self.command_type = "ERROR"
        self.data = {
            'code': error_code,
            'message': error_message,
            'details': details or {}
        }


def generate_alignment_output(dx, dy, dtheta,
                              detection_rate=100.0,
                              error_pos_p95=None,
                              subset="unknown"):
    """
    生成对准输出JSON

    参数:
        dx, dy, dtheta: 姿态偏差
        detection_rate: 检测率
        error_pos_p95: 95分位位置误差
        subset: 数据子集

    返回:
        JSON格式字符串
    """
    # 计算置信度
    if detection_rate >= 98:
        confidence = 0.95
    elif detection_rate >= 85:
        confidence = 0.80
    else:
        confidence = 0.50

    # 质量分数
    if error_pos_p95 is not None:
        if error_pos_p95 < 0.1:
            quality = 0.95
        elif error_pos_p95 < 0.2:
            quality = 0.80
        elif error_pos_p95 < 0.3:
            quality = 0.60
        else:
            quality = 0.40
    else:
        quality = confidence

    cmd = AlignmentCommand(dx, dy, dtheta, confidence, detection_rate, quality,
                         subset_info={'subset': subset, 'p95_error_mm': error_pos_p95})

    return cmd.to_json(indent=2)


def generate_batch_output(results_list):
    """
    生成批量处理输出

    参数:
        results_list: 结果列表

    返回:
        JSON格式字符串
    """
    output = {
        'timestamp': datetime.now().strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3],
        'command': 'BATCH_ALIGN',
        'summary': {
            'total': len(results_list),
            'success': sum(1 for r in results_list if r.get('success', False)),
            'failed': sum(1 for r in results_list if not r.get('success', False))
        },
        'results': results_list
    }

    return json.dumps(output, indent=2)


def export_results_to_json(results_dict, output_path):
    """
    导出结果为JSON文件

    参数:
        results_dict: 结果字典
        output_path: 输出路径
    """
    output = {
        'timestamp': datetime.now().strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3],
        'command': 'EXPORT_RESULTS',
        'data': results_dict
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"Results exported to: {output_path}")


def print_command_example():
    """打印命令示例"""
    print("\n" + "=" * 70)
    print("TS-FlyAlign Control Command Examples")
    print("=" * 70)

    # 示例1: 对准命令
    align_cmd = generate_alignment_output(
        dx=0.052, dy=-0.048, dtheta=0.019,
        detection_rate=100.0,
        error_pos_p95=0.082,
        subset="clean"
    )
    print("\n[ALIGN Command]")
    print(align_cmd)

    # 示例2: 飞拍补偿命令
    comp_cmd = CompensationCommand(
        dx_vision=0.052, dy_vision=-0.048,
        vx=100.0, vy=0.0,
        t_exp=2.0, t_trigger=1.0, t_process=50.0, t_comm=5.0
    )
    print("\n[COMPENSATE Command]")
    print(comp_cmd.to_json(indent=2))

    # 示例3: 状态命令
    status_cmd = StatusCommand(
        status="READY",
        message="System initialized",
        metrics={'detection_rate': 100.0, 'avg_error_x': 0.050}
    )
    print("\n[STATUS Command]")
    print(status_cmd.to_json(indent=2))

    print("=" * 70)


def main():
    """主函数 - 演示控制命令输出"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    print("TS-FlyAlign Control Interface")
    print("-" * 50)

    # 打印示例命令
    print_command_example()

    # 导出示例结果
    results_dir = os.path.join(project_root, 'data', 'results')

    # 生成示例对准结果
    sample_alignment = {
        'image_name': 'sample.png',
        'dx': 0.052,
        'dy': -0.048,
        'dtheta': 0.019,
        'detection_rate': 100.0,
        'error_x': 0.050,
        'error_y': 0.047,
        'subset': 'clean'
    }

    # 输出JSON格式
    output_path = os.path.join(results_dir, 'control_command_example.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump({
            'timestamp': datetime.now().strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3],
            'command': 'ALIGN',
            'data': sample_alignment
        }, f, indent=2, ensure_ascii=False)

    print(f"\nExample output saved to: {output_path}")


if __name__ == "__main__":
    main()