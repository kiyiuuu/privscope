"""Set-based compliance comparison between declared and actual data collection.

Performs set operations to identify:
  1. Undeclared collection (actual - declared): data collected but not in privacy policy
  2. False declarations (declared - actual): declared but not observed
  3. Consistent fields (declared ∩ actual): properly disclosed collections
"""

import json
import os
from typing import List, Dict, Set, Tuple
from config.settings import settings
from utils import logger


class SetComparator:
    """
    Compare privacy policy declarations with actual data collection using set theory.

    After semantic alignment, performs:
      - Declared_Set - Actual_Mapped = False Declarations
      - Actual_Set - Declared_Mapped = Undeclared Collection (VIOLATIONS)
      - Declared_Set ∩ Actual_Mapped = Compliant
    """

    @staticmethod
    def compare(declared_fields: List[Dict], alignment_result: Dict) -> Dict:
        """
        Run set-based compliance comparison.

        Args:
            declared_fields: from Module 1 (list of {data_type, purpose, ...})
            alignment_result: from SemanticAligner.align()

        Returns:
            Compliance report dict
        """
        # Build sets
        declared_set = set()
        for f in declared_fields:
            dtype = f.get("data_type", "")
            if dtype and dtype != "未说明":
                declared_set.add(dtype)

        aligned_map = alignment_result.get("aligned_map", {})

        # Actual fields that have been mapped to declared types
        actual_mapped_to_declared = set(aligned_map.values())

        # Actual fields (original names)
        actual_set = set(aligned_map.keys())
        # Add unmatched actual fields
        for ua in alignment_result.get("unmatched_actual", []):
            actual_set.add(ua)

        # --- Set Operations ---
        # False declarations: declared but never observed
        false_declarations = declared_set - actual_mapped_to_declared

        # Undeclared collection: actual fields that don't map to any declared type
        undeclared = set(alignment_result.get("unmatched_actual", []))

        # Compliant: matched fields (declared and observed)
        compliant = actual_mapped_to_declared & declared_set

        # --- Violation Classification ---
        violations = []
        if undeclared:
            violations.append({
                "type": "undeclared_collection",
                "severity": "high",
                "description": f"检测到{len(undeclared)}项未在隐私政策中声明的数据收集",
                "fields": sorted(list(undeclared)),
            })
        if false_declarations:
            violations.append({
                "type": "false_declaration",
                "severity": "medium",
                "description": f"检测到{len(false_declarations)}项声明但未实际收集的字段",
                "fields": sorted(list(false_declarations)),
            })

        # --- Statistics ---
        total_declared = len(declared_set)
        total_actual = len(actual_set)
        total_matched = len(compliant)
        violation_rate = (len(undeclared) + len(false_declarations)) / max(total_declared + total_actual, 1)

        report = {
            "summary": {
                "total_declared_fields": total_declared,
                "total_actual_fields": total_actual,
                "matched_fields": total_matched,
                "false_declarations": len(false_declarations),
                "undeclared_collections": len(undeclared),
                "violation_rate": round(violation_rate, 4),
                "is_compliant": len(violations) == 0,
            },
            "compliant_fields": sorted(list(compliant)),
            "false_declarations": sorted(list(false_declarations)),
            "undeclared_collections": sorted(list(undeclared)),
            "violations": violations,
            "alignment_details": {
                "matches": alignment_result.get("matches", []),
                "unmatched_declared": alignment_result.get("unmatched_declared", []),
                "unmatched_actual": alignment_result.get("unmatched_actual", []),
            },
        }

        logger.info(
            f"Compliance check: {total_matched} matched, "
            f"{len(false_declarations)} false decl, "
            f"{len(undeclared)} undeclared, "
            f"violation_rate={violation_rate:.2%}"
        )
        return report

    @staticmethod
    def save_report(report: Dict, app_name: str) -> str:
        """Save compliance report to JSON file."""
        path = os.path.join(settings.outputs_dir, f"{app_name}_compliance_report.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        logger.info(f"Compliance report saved to {path}")
        return path

    @staticmethod
    def generate_summary(report: Dict) -> str:
        """Generate a human-readable summary string."""
        s = report["summary"]
        lines = [
            "=" * 50,
            f"  隐私合规检测报告 - Compliance Report",
            "=" * 50,
            f"  声明字段数:       {s['total_declared_fields']}",
            f"  实际采集字段数:   {s['total_actual_fields']}",
            f"  匹配字段数:       {s['matched_fields']}",
            f"  虚假声明数:       {s['false_declarations']}",
            f"  未声明采集数:     {s['undeclared_collections']}",
            f"  违规率:           {s['violation_rate']:.2%}",
            f"  合规状态:         {'合规' if s['is_compliant'] else '不合规'}",
            "-" * 50,
        ]
        if report["violations"]:
            lines.append("  违规详情:")
            for v in report["violations"]:
                lines.append(f"    [{v['severity'].upper()}] {v['type']}: {v['description']}")
                for f in v["fields"][:5]:
                    lines.append(f"      - {f}")
        lines.append("=" * 50)
        return "\n".join(lines)
