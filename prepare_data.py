#!/usr/bin/env python3
"""
Generate synthetic training data for PrivScope modules.

Creates:
  1. UI component detection data (synthetic screenshots with labeled controls)
  2. Privacy policy samples (JSON, HTML, image-based examples)
  3. Network request samples for traffic analysis testing

All generated data fits the small-model training constraints (6GB VRAM).
"""

import os
import json
import argparse
import random
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

# ====================== 新增：解决中文乱码的字体加载 ======================
# Windows系统自带中文字体路径，优先微软雅黑，备选宋体
FONT_PATH = "C:/Windows/Fonts/msyh.ttc"
try:
    title_font = ImageFont.truetype(FONT_PATH, 28)   # 大标题字体
    body_font = ImageFont.truetype(FONT_PATH, 18)    # 正文字体
    ui_font = ImageFont.truetype(FONT_PATH, 14)      # UI按钮小字体
except:
    # 兜底：加载系统默认字体，避免报错
    title_font = ImageFont.load_default()
    body_font = ImageFont.load_default()
    ui_font = ImageFont.load_default()
# UI component colors for synthetic generation
COMPONENT_STYLES = {
    "button":      {"color": (52, 152, 219), "shape": "rect",   "min_w": 60, "max_w": 200, "min_h": 30, "max_h": 50},
    "card":        {"color": (236, 240, 241), "shape": "rect",   "min_w": 150, "max_w": 350, "min_h": 80, "max_h": 200},
    "checkbox":    {"color": (46, 204, 113),  "shape": "square", "min_w": 20, "max_w": 30, "min_h": 20, "max_h": 30},
    "edit_text":   {"color": (255, 255, 255), "shape": "rect",   "min_w": 120, "max_w": 300, "min_h": 30, "max_h": 50},
    "icon":        {"color": (155, 89, 182),  "shape": "square", "min_w": 24, "max_w": 48, "min_h": 24, "max_h": 48},
    "modal":       {"color": (44, 62, 80),    "shape": "rect",   "min_w": 200, "max_w": 400, "min_h": 150, "max_h": 300},
    "radio_button": {"color": (39, 174, 96),  "shape": "circle", "min_w": 18, "max_w": 28, "min_h": 18, "max_h": 28},
    "switch_btn":  {"color": (243, 156, 18),  "shape": "rect",   "min_w": 40, "max_w": 60, "min_h": 20, "max_h": 30},
    "progress_bar": {"color": (52, 152, 219), "shape": "rect",   "min_w": 100, "max_w": 300, "min_h": 8, "max_h": 15},
    "toolbar":     {"color": (52, 73, 94),    "shape": "rect",   "min_w": 300, "max_w": 500, "min_h": 40, "max_h": 60},
    "top_bar":     {"color": (44, 62, 80),    "shape": "rect",   "min_w": 300, "max_w": 500, "min_h": 30, "max_h": 50},
}

PRIVACY_TEXTS = [
    {
        "data_type": "手机号",
        "purpose": "账号注册与身份验证",
        "scenario": "用户注册",
        "description": "在您注册账号时，我们需要收集您的手机号码用于身份验证和安全保护。",
    },
    {
        "data_type": "位置信息",
        "purpose": "提供附近服务推荐",
        "scenario": "使用地图导航或附近商家搜索功能",
        "description": "当您使用位置相关服务时，我们会收集您的GPS位置信息以提供精准服务。",
    },
    {
        "data_type": "设备标识",
        "purpose": "保障账号安全与设备绑定",
        "scenario": "应用启动时自动采集",
        "description": "为保障您的账号安全，我们会收集您的设备标识符（包括IMEI、MAC地址等）。",
    },
    {
        "data_type": "身份证号",
        "purpose": "实名认证与合规要求",
        "scenario": "进行支付、购买等需要实名认证的操作",
        "description": "根据法律法规要求，在进行特定操作时需收集您的身份证号码用于实名认证。",
    },
    {
        "data_type": "通讯录",
        "purpose": "好友匹配与社交互动",
        "scenario": "邀请好友、查找好友",
        "description": "为帮助您发现已注册的好友，经您授权后我们会访问您的通讯录信息。",
    },
    {
        "data_type": "相册",
        "purpose": "用户头像设置与内容分享",
        "scenario": "上传头像或分享图片",
        "description": "当您需要上传头像或分享照片时，我们会申请访问您的相册权限。",
    },
    {
        "data_type": "摄像头",
        "purpose": "扫码支付与视频录制",
        "scenario": "扫描二维码或录制视频",
        "description": "当您使用扫码功能或录制视频时，我们会申请调用您的摄像头。",
    },
    {
        "data_type": "麦克风",
        "purpose": "语音输入与语音通话",
        "scenario": "语音搜索、语音通话",
        "description": "当您使用语音功能时，我们会申请调用您的麦克风权限。",
    },
    {
        "data_type": "邮箱",
        "purpose": "账号找回与通知服务",
        "scenario": "密码找回、账单通知",
        "description": "为提供账号安全保护，我们会收集您的电子邮箱地址用于密码找回和重要通知。",
    },
    {
        "data_type": "银行卡号",
        "purpose": "支付与交易处理",
        "scenario": "绑定银行卡或进行支付",
        "description": "为完成支付交易，您需要提供银行卡号等支付信息，我们通过加密传输保障信息安全。",
    },
]


def generate_ui_component_data(output_dir: str, num_images: int = 200):
    """Generate synthetic UI screenshots with labeled components."""
    out_dir = Path(output_dir) / "ui_components"
    img_dir = out_dir / "images"
    lbl_dir = out_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    annotations = {"train": {}, "val": {}}

    for split_name, count in [("train", int(num_images * 0.8)), ("val", int(num_images * 0.2))]:
        for i in range(count):
            img_w, img_h = 518, 518  # DINOv2 input size
            img = Image.new("RGB", (img_w, img_h), (245, 247, 250))
            draw = ImageDraw.Draw(img)

            # Add a top bar
            draw.rectangle([0, 0, img_w, 45], fill=(44, 62, 80))
            draw.text((16, 12), "小程序隐私设置", fill=(255, 255, 255), font=title_font)

            # Random background content
            for _ in range(random.randint(5, 15)):
                rx = random.randint(0, img_w - 50)
                ry = random.randint(60, img_h - 30)
                draw.rectangle([rx, ry, rx + random.randint(30, 200), ry + random.randint(15, 35)],
                            fill=(random.randint(230, 250), random.randint(230, 250), random.randint(230, 250)))

            labels = []
            num_components = random.randint(5, 18)
            for _ in range(num_components):
                comp_type = random.choice(list(COMPONENT_STYLES.keys()))
                style = COMPONENT_STYLES[comp_type]
                w = random.randint(style["min_w"], style["max_w"])
                h = random.randint(style["min_h"], style["max_h"])
                max_w = min(w, img_w - 40)  # 预留至少20像素边距
                max_h = min(h, img_h - 40)
# 重新生成合法坐标
                x = random.randint(10, img_w - max_w - 10)
                y = random.randint(10, img_h - max_h - 10)

                if style["shape"] == "rect":
                    draw.rectangle([x, y, x + w, y + h], fill=style["color"], outline=(180, 180, 180))
                elif style["shape"] == "square":
                    draw.rectangle([x, y, x + w, y + h], fill=style["color"], outline=(180, 180, 180))
                elif style["shape"] == "circle":
                    draw.ellipse([x, y, x + w, y + h], fill=style["color"])

                # Add text label for some controls
                if comp_type in ("button", "edit_text", "checkbox"):
                    label_text = random.choice([
                        "手机号", "获取位置", "授权登录", "提交", "下一步",
                        "确认", "取消", "身份证号", "姓名", "银行卡号",
                        "验证码", "密码", "同意协议", "允许", "拒绝",
                    ])
                    draw.text((x + 4, y + 4), label_text, fill=(0, 0, 0), font=ui_font)

                # YOLO format: class_id cx cy w h (normalized)
                cx = (x + w / 2) / img_w
                cy = (y + h / 2) / img_h
                nw = w / img_w
                nh = h / img_h
                class_id = list(COMPONENT_STYLES.keys()).index(comp_type) + 1  # Skip background
                labels.append(f"{class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

            img_name = f"{split_name}_{i:04d}.png"
            img.save(img_dir / img_name)
            (lbl_dir / f"{split_name}_{i:04d}.txt").write_text("\n".join(labels))
            annotations[split_name][str(img_dir / img_name)] = {
                "class_id": [int(l.split()[0]) for l in labels],
                "bbox": [[float(x) for x in l.split()[1:5]] for l in labels],
            }

    # Save annotations
    for split_name in ["train", "val"]:
        with open(out_dir / f"{split_name}.json", "w", encoding="utf-8") as f:
            json.dump(annotations[split_name], f, ensure_ascii=False, indent=2)

    print(f"Generated {num_images} UI component images to {out_dir}")
    return out_dir


def generate_privacy_policy_data(output_dir: str):
    """Generate sample privacy policies in all three formats."""
    out_dir = Path(output_dir) / "privacy_policies"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. JSON format
    json_policy = {
        "privacy_policy": [
            {"信息类型": item["data_type"], "使用目的": item["purpose"],
             "收集场景": item["scenario"]}
            for item in PRIVACY_TEXTS[:5]
        ]
    }
    with open(out_dir / "sample_policy.json", "w", encoding="utf-8") as f:
        json.dump(json_policy, f, ensure_ascii=False, indent=2)

    # 2. HTML format
    html_parts = ["<html><body><div class='privacy-policy'><h2>隐私政策</h2><p>更新日期：2024年1月1日</p>"]
    for item in PRIVACY_TEXTS:
        html_parts.append(f"<section><h3>{item['data_type']}</h3><p>{item['description']}</p></section>")
    html_parts.append("</div></body></html>")
    html_policy = "\n".join(html_parts)
    with open(out_dir / "sample_policy.html", "w", encoding="utf-8") as f:
        f.write(html_policy)

    # 3. 图片格式隐私政策 【中文乱码核心修复】
    img_width, img_height = 750, 1334
    img = Image.new("RGB", (img_width, img_height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    current_y = 40  # 文字起始Y坐标
    # 渲染大标题（强制中文字体）
    draw.text((30, current_y), "隐私政策", fill=(0, 0, 0), font=title_font)
    current_y += 50

    # 渲染更新日期
    draw.text((30, current_y), "更新日期：2024年1月1日", fill=(60, 60, 60), font=body_font)
    current_y += 40

    # 循环渲染每一条隐私政策正文
    for item in PRIVACY_TEXTS:
        # 渲染小标题（数据类型）
        draw.text((30, current_y), item["data_type"], fill=(0, 0, 0), font=body_font)
        current_y += 28

        # 正文自动换行，避免超出图片宽度
        desc_text = item["description"]
        line_max_length = 28  # 每行最多28个字，适配750宽度
        text_lines = [desc_text[i:i+line_max_length] for i in range(0, len(desc_text), line_max_length)]
        
        # 逐行渲染正文（强制中文字体）
        for line in text_lines:
            draw.text((30, current_y), line, fill=(60, 60, 60), font=body_font)
            current_y += 25  # 固定行高，避免文字重叠
        
        # 段落间距
        current_y += 15
        # 超出图片高度直接停止，避免渲染到画面外
        if current_y > img_height - 50:
            break

    # 强制覆盖保存图片
    img.save(out_dir / "sample_policy_image.png", quality=95)
    print(f"Generated privacy policy samples to {out_dir}")
    return out_dir

def generate_network_sample_data(output_dir: str):
    """Generate sample network request data for traffic analyzer testing."""
    out_dir = Path(output_dir) / "network_samples"
    out_dir.mkdir(parents=True, exist_ok=True)

    sample_requests = []
    for i, item in enumerate(PRIVACY_TEXTS[:8]):
        req = {
            "timestamp": 1700000000.0 + i * 5.0,
            "url": f"https://api.miniapp.example.com/v1/user/{item['data_type']}",
            "host": "api.miniapp.example.com",
            "path": f"/v1/user/{item['data_type']}",
            "method": "POST",
            "headers": {
                "Content-Type": "application/json",
                "Authorization": "Bearer eyJhbGci...",
                "User-Agent": "MicroMessenger/8.0.60",
            },
            "query_params": {"appid": "wx1234567890", "version": "1.0.0"},
            "body": {
                item["data_type"]: f"sample_{item['data_type']}_value",
                "user_id": "user_12345",
                "timestamp": 1700000000 + i * 5,
            },
        }
        sample_requests.append(req)

    with open(out_dir / "sample_requests.json", "w", encoding="utf-8") as f:
        json.dump(sample_requests, f, ensure_ascii=False, indent=2)

    # Also generate interaction log sample
    interaction_log = []
    for i in range(10):
        interaction_log.append({
            "timestamp": 1700000000.0 + i * 3.0,
            "action_idx": i * 20 + 5,
            "grid_cell": [random.randint(0, 19), random.randint(0, 19)],
            "tap_coord": [random.randint(0, 1080), random.randint(0, 1920)],
            "reward": random.uniform(-5, 50),
            "page_changed": i % 3 == 0,
            "source_page_hash": random.randint(1000, 9999),
            "target_page_hash": random.randint(1000, 9999),
            "detections": [
                {
                    "class_name": random.choice(list(COMPONENT_STYLES.keys())),
                    "center": [random.randint(0, 1080), random.randint(0, 1920)],
                    "ocr_text": random.choice(["手机号", "获取位置", "授权登录", "", "确认", ""]),
                    "is_sensitive": random.random() < 0.3,
                }
            ],
        })
    with open(out_dir / "sample_interaction_log.json", "w", encoding="utf-8") as f:
        json.dump(interaction_log, f, ensure_ascii=False, indent=2)

    print(f"Generated network samples to {out_dir}")
    return out_dir


def main():
    parser = argparse.ArgumentParser(description="Generate training data for PrivScope")
    parser.add_argument("--output-dir", default="data/train", help="Output directory")
    parser.add_argument("--num-images", type=int, default=200, help="Number of UI images")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Generating UI component detection data...")
    generate_ui_component_data(str(output_dir), args.num_images)

    print("Generating privacy policy samples...")
    generate_privacy_policy_data(str(output_dir))

    print("Generating network traffic samples...")
    generate_network_sample_data(str(output_dir))

    print(f"\nAll data generated in {output_dir}")
    print("Data structure:")
    print(f"  {output_dir}/")
    print(f"    ui_components/")
    print(f"      images/   - UI screenshots")
    print(f"      labels/   - YOLO-format labels")
    print(f"      train.json / val.json - Annotation files")
    print(f"    privacy_policies/")
    print(f"      sample_policy.json / .html / _image.png")
    print(f"    network_samples/")
    print(f"      sample_requests.json")
    print(f"      sample_interaction_log.json")


if __name__ == "__main__":
    main()
