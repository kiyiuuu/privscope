#!/usr/bin/env python3
"""
PrivScope: Mini-Program Privacy Compliance Detection System

Main pipeline integrating all four modules:
  1. Multi-modal privacy policy field extraction
  2. RL-based UI automation testing
  3. Network traffic analysis (mitmproxy)
  4. Privacy compliance comparison

Usage:
    # Full pipeline with ADB device
    python main.py --app-name "测试小程序" --adb-serial <device_id>

    # Policy extraction only (offline, no device needed)
    python main.py --mode policy_only --policy-path policy.json

    # UI exploration + traffic capture (skip policy extraction)
    python main.py --mode ui_traffic --app-name "测试小程序"

    # Compliance check only (use existing JSON files)
    python main.py --mode compliance_only --declared-file outputs/xxx_privacy_declaration.json
                                           --actual-file outputs/xxx_actual_calls.json
"""

import argparse
import json
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.settings import settings
from utils import logger


def parse_args():
    parser = argparse.ArgumentParser(
        description="PrivScope - 小程序隐私合规检测系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--mode", choices=["full", "policy_only", "ui_traffic", "compliance_only"],
                        default="full", help="运行模式 (默认: full)")
    parser.add_argument("--app-name", type=str, default="unknown_app",
                        help="小程序名称标识")
    parser.add_argument("--policy-path", type=str,
                        help="隐私政策文件路径 (JSON/HTML/图像)")
    parser.add_argument("--policy-text", type=str,
                        help="隐私政策文本 (直接输入)")
    parser.add_argument("--adb-serial", type=str,
                        help="ADB设备序列号")
    parser.add_argument("--declared-file", type=str,
                        help="已有的声明字段JSON文件路径")
    parser.add_argument("--actual-file", type=str,
                        help="已有的实际调用JSON文件路径")
    parser.add_argument("--no-llm", action="store_true",
                        help="禁用LLM，使用规则匹配")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="输出目录")
    return parser.parse_args()


def run_policy_extraction(args) -> str:
    """Module 1: Extract structured fields from multi-modal privacy policy."""
    logger.info("=" * 50)
    logger.info("Module 1: Privacy Policy Field Extraction")
    logger.info("=" * 50)

    from modules.policy_extractor import (
        PolicyClassifier, JSONPolicyParser, HTMLPolicyParser,
        OCRPolicyEngine, LLMFieldExtractor,
    )

    app_name = args.app_name

    # Determine input source
    policy_text = None
    if args.policy_text:
        policy_text = args.policy_text
        logger.info("Using direct text input")
    elif args.policy_path:
        path = Path(args.policy_path)
        logger.info(f"Loading policy from: {path}")
        # Classify
        policy_type = PolicyClassifier.classify(path)
        logger.info(f"Detected policy type: {policy_type.value}")

        if policy_type.value == "json":
            fields = JSONPolicyParser.parse(path)
            # Convert JSON-parsed fields to normalized text for LLM
            policy_text = json.dumps(fields, ensure_ascii=False)
        elif policy_type.value == "html":
            policy_text = HTMLPolicyParser.parse(path)
        elif policy_type.value == "image":
            ocr = OCRPolicyEngine.get_instance()
            policy_text = ocr.extract(str(path))
        else:
            policy_text = HTMLPolicyParser.parse(path)
    else:
        logger.error("No policy input provided. Use --policy-path or --policy-text")
        sys.exit(1)

    logger.info(f"Normalized policy text length: {len(policy_text)} chars")

    # LLM extraction
    if args.no_llm:
        logger.info("LLM disabled, using JSON/rule-based extraction only")
        if args.policy_path:
            ptype = PolicyClassifier.classify(args.policy_path)
            if ptype.value == "json":
                fields = JSONPolicyParser.parse(args.policy_path)
                output = {"app_name": app_name, "fields": fields, "source": str(args.policy_path)}
            else:
                output = {"app_name": app_name, "fields": [], "raw_text": policy_text}
        else:
            output = {"app_name": app_name, "fields": [], "raw_text": policy_text}
    else:
        extractor = LLMFieldExtractor()
        fields = extractor.extract(policy_text)
        output = {
            "app_name": app_name,
            "fields": fields,
            "field_count": len(fields),
            "source": args.policy_path or "direct_text",
        }

    # Save
    path = os.path.join(settings.outputs_dir, f"{app_name}_privacy_declaration.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    logger.info(f"Declaration saved: {path}")
    logger.info(f"Extracted {len(output.get('fields', []))} fields")
    return path


def run_ui_traffic(args) -> tuple:
    """Module 2+3: UI automation exploration + network traffic capture."""
    logger.info("=" * 50)
    logger.info("Module 2 & 3: UI Automation + Traffic Capture")
    logger.info("=" * 50)

    from modules.ui_automation import (
        ADBController, DinoDetector, OCRLabeler,
        GridEnvironment, GridPPO, CuriosityReward, UIExplorer,
    )
    from modules.traffic_analyzer import MitmProxyCapture

    app_name = args.app_name

    # Initialize ADB
    adb = ADBController(serial=args.adb_serial)
    logger.info(f"Device screen size: {adb.screen_size}")

    # Initialize detector and labeler
    detector = DinoDetector()
    labeler = OCRLabeler()

    # Create grid environment
    env = GridEnvironment(
        adb, detector, labeler,
        grid_size=settings.grid_size,
        screen_w=adb.screen_size[0],
        screen_h=adb.screen_size[1],
    )
    env.curiosity = CuriosityReward()

    # Create GridPPO agent
    ppo = GridPPO(
        state_dim=256,
        grid_size=settings.grid_size,
        lr=settings.lr_ppo,
        gamma=settings.gamma,
        epsilon=settings.epsilon,
    )

    # Start mitmproxy
    proxy = MitmProxyCapture()
    proxy.start()
    logger.info(f"mitmproxy running on port {settings.mitm_port}")
    logger.info("Configure device proxy to: <host_ip>:{settings.mitm_port}")

    try:
        # Run exploration
        explorer = UIExplorer(adb, detector, labeler, env, ppo)
        interaction_log = explorer.explore()
        explorer.save_interaction_log(app_name)
    finally:
        # Collect traffic
        requests = proxy.stop_and_collect()

    # Build triple map and save actual calls
    triples = MitmProxyCapture.build_triple_map(requests, interaction_log)
    actual_path = MitmProxyCapture.save_actual_calls(triples, app_name)
    interaction_path = os.path.join(settings.outputs_dir, f"{app_name}_interaction_log.json")

    logger.info(f"Captured {len(requests)} requests, {len(triples)} triples")
    return interaction_path, actual_path


def run_compliance_check(args, declared_path: str = None, actual_path: str = None) -> str:
    """Module 4: Compare declared policy vs actual data collection."""
    logger.info("=" * 50)
    logger.info("Module 4: Privacy Compliance Comparison")
    logger.info("=" * 50)

    from modules.compliance_checker import SemanticAligner, SetComparator

    app_name = args.app_name

    # Load declared fields
    if args.declared_file:
        declared_path = args.declared_file
    if not declared_path or not os.path.exists(declared_path):
        logger.error(f"Declared file not found: {declared_path}")
        sys.exit(1)
    with open(declared_path, "r", encoding="utf-8") as f:
        declared_data = json.load(f)
    declared_fields = declared_data.get("fields", declared_data if isinstance(declared_data, list) else [])

    # Load actual fields
    if args.actual_file:
        actual_path = args.actual_file
    if not actual_path or not os.path.exists(actual_path):
        logger.error(f"Actual calls file not found: {actual_path}")
        sys.exit(1)
    with open(actual_path, "r", encoding="utf-8") as f:
        actual_data = json.load(f)
    actual_fields = actual_data.get("unique_fields", [])
    logger.info(f"Loaded {len(declared_fields)} declared fields, {len(actual_fields)} actual fields")

    # Semantic alignment
    if args.no_llm:
        logger.info("LLM disabled, using synonym-based alignment only")
        aligner = SemanticAligner()
        # Override _llm_align to skip LLM
        aligner._llm_align = lambda d, a: []
    else:
        aligner = SemanticAligner()
    alignment = aligner.align(declared_fields, actual_fields)

    # Set comparison
    report = SetComparator.compare(declared_fields, alignment)
    report_path = SetComparator.save_report(report, app_name)

    # Print summary
    print("\n" + SetComparator.generate_summary(report))

    return report_path


def main():
    args = parse_args()

    if args.output_dir:
        settings.outputs_dir = args.output_dir
    os.makedirs(settings.outputs_dir, exist_ok=True)

    logger.info(f"PrivScope starting in mode: {args.mode}")
    logger.info(f"Output directory: {settings.outputs_dir}")

    declared_path = None
    actual_path = None

    if args.mode == "full":
        # Phase 1: Policy extraction
        declared_path = run_policy_extraction(args)

        # Phase 2: UI automation + traffic capture
        interaction_path, actual_path = run_ui_traffic(args)

        # Phase 3: Compliance comparison
        report_path = run_compliance_check(args, declared_path, actual_path)

    elif args.mode == "policy_only":
        declared_path = run_policy_extraction(args)

    elif args.mode == "ui_traffic":
        interaction_path, actual_path = run_ui_traffic(args)

    elif args.mode == "compliance_only":
        report_path = run_compliance_check(args)

    logger.info("=" * 50)
    logger.info("PrivScope finished successfully")
    if declared_path:
        logger.info(f"  Declaration: {declared_path}")
    if actual_path:
        logger.info(f"  Actual calls: {actual_path}")
    if 'report_path' in locals():
        logger.info(f"  Report:       {report_path}")
    logger.info("=" * 50)


if __name__ == "__main__":
    main()
