"""
ai_report.py - Claude AI-Powered Maintenance Report Generator
Claude AI驱动的维护报告生成器

Integration Point (集成点):
This module demonstrates LLM integration in an industrial ML pipeline.
本模块展示了LLM在工业ML流水线中的集成。

How it works (工作原理):
1. Collect model predictions and evaluation metrics (收集模型预测和评估指标)
2. Format them as structured context for Claude (格式化为Claude的结构化上下文)
3. Claude generates a professional maintenance report (Claude生成专业维护报告)
4. Report includes: risk assessment, recommendations, maintenance schedule
   报告包含：风险评估、建议、维护计划

Interview Talking Point (面试话术):
"I integrated Claude API to auto-generate maintenance reports from model outputs.
 This bridges the gap between ML predictions and actionable business decisions.
 The LLM receives structured prediction data and produces human-readable reports
 that maintenance engineers can directly act upon — demonstrating practical
 AI-in-the-loop deployment thinking."
"""

import os
import json
import numpy as np
from typing import Dict, Optional
from datetime import datetime


def generate_maintenance_report(
    model_results: Dict[str, Dict[str, float]],
    predictions: Dict[str, np.ndarray],
    true_rul: np.ndarray,
    config: dict,
    api_key: Optional[str] = None,
) -> str:
    """
    Generate an AI-powered maintenance report using Claude API.
    使用Claude API生成AI驱动的维护报告

    Architecture Decision (架构决策):
    We use a structured prompt template with model metrics and predictions
    embedded as context. This ensures Claude's response is grounded in
    actual data rather than hallucinating.
    我们使用结构化提示模板，将模型指标和预测嵌入为上下文。
    这确保Claude的回答基于实际数据而非幻觉。

    Args:
        model_results: Dict of model metrics {model_name: {metric: value}}
        predictions: Dict of predictions {model_name: np.array}
        true_rul: True RUL values
        config: Configuration dictionary
        api_key: Anthropic API key (from env or parameter)

    Returns:
        Generated maintenance report string
    """
    # Resolve API key (解析API密钥)
    if api_key is None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")

    if not api_key:
        print("[AI Report] No API key found. Generating template report instead.")
        return _generate_template_report(model_results, predictions, true_rul)

    try:
        import anthropic

        client = anthropic.Anthropic(api_key=api_key)

        # Build the data context for Claude
        # 为Claude构建数据上下文
        context = _build_report_context(model_results, predictions, true_rul)

        # Create the prompt
        prompt = f"""You are an expert industrial maintenance engineer AI assistant.
Based on the following predictive maintenance analysis results, generate a 
professional maintenance report.

## Analysis Data

{context}

## Report Requirements

Generate a report with the following sections:
1. **Executive Summary**: Brief overview of the analysis (2-3 sentences)
2. **Model Performance Assessment**: Which model performs better and why
3. **Risk Assessment**: Identify engines at highest risk (lowest predicted RUL)
4. **Maintenance Recommendations**: Specific actionable recommendations
5. **Maintenance Priority Schedule**: Categorize engines into urgency tiers:
   - CRITICAL (RUL < 20): Immediate inspection required
   - HIGH (RUL 20-50): Schedule maintenance within 1 week
   - MEDIUM (RUL 50-80): Monitor closely, schedule within 1 month
   - LOW (RUL > 80): Continue normal operations

Keep the report professional, concise, and actionable.
Use specific numbers from the data provided."""

        claude_cfg = config.get("claude", {})
        model_name = claude_cfg.get("model", "claude-sonnet-4-20250514")
        max_tokens = claude_cfg.get("max_tokens", 2000)

        # Call Claude API
        # 调用Claude API
        message = client.messages.create(
            model=model_name,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )

        report = message.content[0].text
        print("[AI Report] Successfully generated report using Claude API")
        return report

    except ImportError:
        print("[AI Report] anthropic package not installed. Using template report.")
        return _generate_template_report(model_results, predictions, true_rul)
    except Exception as e:
        print(f"[AI Report] API call failed: {e}. Using template report.")
        return _generate_template_report(model_results, predictions, true_rul)


def _build_report_context(
    model_results: Dict[str, Dict[str, float]],
    predictions: Dict[str, np.ndarray],
    true_rul: np.ndarray,
) -> str:
    """
    Build structured context string from model results.
    从模型结果构建结构化上下文字符串

    This is a key prompt engineering technique (关键的提示工程技术):
    Structure the data clearly so the LLM can reference specific values.
    清晰地组织数据，使LLM能够引用具体值。
    """
    lines = []

    # Model comparison metrics
    lines.append("### Model Performance Metrics")
    for model_name, metrics in model_results.items():
        lines.append(f"\n**{model_name}:**")
        for metric, value in metrics.items():
            lines.append(f"  - {metric}: {value:.4f}")

    # Determine best model (based on RMSE)
    best_model = min(model_results, key=lambda x: model_results[x]["RMSE"])
    lines.append(f"\n**Best model (by RMSE): {best_model}**")

    # Engine-level predictions from best model
    best_preds = predictions[best_model]
    lines.append(f"\n### Engine-Level Predictions ({best_model})")
    lines.append(f"Total engines: {len(best_preds)}")
    lines.append(f"Prediction range: {best_preds.min():.1f} to {best_preds.max():.1f} cycles")
    lines.append(f"Mean predicted RUL: {best_preds.mean():.1f} cycles")

    # Risk categorization
    critical = np.sum(best_preds < 20)
    high = np.sum((best_preds >= 20) & (best_preds < 50))
    medium = np.sum((best_preds >= 50) & (best_preds < 80))
    low = np.sum(best_preds >= 80)

    lines.append(f"\n### Risk Distribution")
    lines.append(f"  - CRITICAL (RUL < 20): {critical} engines")
    lines.append(f"  - HIGH (RUL 20-50): {high} engines")
    lines.append(f"  - MEDIUM (RUL 50-80): {medium} engines")
    lines.append(f"  - LOW (RUL > 80): {low} engines")

    # Top 5 most critical engines
    engine_indices = np.argsort(best_preds)[:5]
    lines.append(f"\n### Top 5 Most Critical Engines")
    for idx in engine_indices:
        lines.append(
            f"  Engine {idx+1}: Predicted RUL = {best_preds[idx]:.1f} cycles "
            f"(Actual: {true_rul[idx]:.1f} cycles)"
        )

    return "\n".join(lines)


def _generate_template_report(
    model_results: Dict[str, Dict[str, float]],
    predictions: Dict[str, np.ndarray],
    true_rul: np.ndarray,
) -> str:
    """
    Generate a template-based report when API is not available.
    当API不可用时生成基于模板的报告

    This fallback ensures the pipeline still works without API access.
    此备用方案确保流水线在无API访问时仍能工作。
    """
    best_model = min(model_results, key=lambda x: model_results[x]["RMSE"])
    best_preds = predictions[best_model]

    critical = np.sum(best_preds < 20)
    high = np.sum((best_preds >= 20) & (best_preds < 50))
    medium = np.sum((best_preds >= 50) & (best_preds < 80))
    low = np.sum(best_preds >= 80)

    report = f"""
# TurboSense Predictive Maintenance Report
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## 1. Executive Summary

Predictive maintenance analysis completed on {len(best_preds)} turbofan engines 
using the NASA C-MAPSS dataset. The {best_model} model achieved the best performance 
with RMSE of {model_results[best_model]['RMSE']:.2f} cycles.

## 2. Model Performance Assessment

"""
    for model_name, metrics in model_results.items():
        marker = " ← Best" if model_name == best_model else ""
        report += f"**{model_name}{marker}:**\n"
        for metric, value in metrics.items():
            report += f"  - {metric}: {value:.4f}\n"
        report += "\n"

    report += f"""## 3. Risk Assessment

Based on {best_model} predictions:
- **CRITICAL** (RUL < 20 cycles): {critical} engines — Immediate inspection required
- **HIGH** (RUL 20-50 cycles): {high} engines — Schedule maintenance within 1 week
- **MEDIUM** (RUL 50-80 cycles): {medium} engines — Monitor closely
- **LOW** (RUL > 80 cycles): {low} engines — Continue normal operations

## 4. Maintenance Recommendations

1. **Immediate Action**: Inspect all {critical} critical engines within 24 hours
2. **Short-term**: Schedule preventive maintenance for {high} high-risk engines
3. **Monitoring**: Increase sensor sampling frequency for medium-risk engines
4. **Data Quality**: Review sensor calibration for improved prediction accuracy

## 5. Top 5 Most Critical Engines

"""
    engine_indices = np.argsort(best_preds)[:5]
    for rank, idx in enumerate(engine_indices, 1):
        report += (
            f"{rank}. Engine {idx+1}: "
            f"Predicted RUL = {best_preds[idx]:.1f} cycles "
            f"(Actual: {true_rul[idx]:.1f} cycles)\n"
        )

    report += """
---
*Report generated by TurboSense Predictive Maintenance Platform*
*Powered by Claude AI (Anthropic)*
"""
    return report


def save_report(report: str, output_path: str):
    """Save report to markdown file. 保存报告为Markdown文件"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"[AI Report] Report saved to {output_path}")
