"""
Research-Safe Clinical Screening Summary & Report Generator
===========================================================
Translates continuous LVEF estimations and optional ground-truth explanation
fidelity metrics into standardized, research-safe screening summaries for
physician review.

IMPORTANT SAFETY NOTICE:
  This module is an automated research-screening prototype, NOT a clinical
  diagnosis, treatment directive, or standalone medical device. Prescriptive
  therapeutic orders (e.g., ICD/GDMT initiation or hospitalization commands)
  are intentionally avoided in favor of physician-review guidance accompanied
  by empirical held-out error context.
"""
from typing import Any, Dict, List, Optional

# Empirical held-out EchoNet-Dynamic TEST error context (N=1,277)
EMPIRICAL_TEST_MAE_PCT: float = 4.2
EMPIRICAL_TEST_LOA_LOW_PCT: float = -10.2
EMPIRICAL_TEST_LOA_HIGH_PCT: float = 11.8


class ClinicalReportGenerator:
    """
    Research-safe screening report generator for AI-assisted echocardiography.
    """

    @staticmethod
    def classify_lvef(lvef: float, gender: Optional[str] = None) -> Dict[str, Any]:
        """
        Map an estimated LVEF value to ASE/EACVI reference ranges using
        research-screening and physician-review wording.
        """
        if gender and gender.upper() == "FEMALE":
            normal_threshold = 54.0
        elif gender and gender.upper() == "MALE":
            normal_threshold = 52.0
        else:
            normal_threshold = 50.0

        if lvef >= normal_threshold:
            category = "Normal LV Systolic Function"
            phenotype = "Preserved Ejection Fraction Range"
            severity = "Normal"
            heart_risk_level = "Low Screening Flag"
            badge_color = "#10b981"
            urgency = "Routine Review"
            prognosis = (
                "Estimated systolic function falls within the normal reference range. "
                "Confirm with standard clinician review as appropriate."
            )
            recommendation = (
                "Automated research-screening estimate only; defer clinical decisions "
                "to qualified physician interpretation."
            )
        elif lvef >= 41.0:
            category = "Mild LV Systolic Dysfunction"
            phenotype = "Mildly Reduced Range (41–49%)"
            severity = "Mild"
            heart_risk_level = "Moderate Screening Flag"
            badge_color = "#f59e0b"
            urgency = "Non-Urgent Physician Review"
            prognosis = (
                "Estimated systolic function falls in the mildly reduced range. "
                "Qualified cardiology review and confirmatory measurement are suggested."
            )
            recommendation = (
                "Research-screening flag for clinician correlation with formal "
                "echocardiographic quantification."
            )
        elif lvef >= 30.0:
            category = "Moderate LV Systolic Dysfunction"
            phenotype = "Moderately Reduced Range (30–40%)"
            severity = "Moderate"
            heart_risk_level = "Elevated Screening Flag"
            badge_color = "#f97316"
            urgency = "Priority Physician Review"
            prognosis = (
                "Estimated systolic function falls in the moderately reduced range. "
                "Priority physician review and confirmatory biplane measurement are suggested."
            )
            recommendation = (
                "Automated screening prototype only — not a treatment directive. "
                "Refer to physician judgment for formal diagnostic workup."
            )
        else:
            category = "Severe LV Systolic Dysfunction"
            phenotype = "Severely Reduced Range (<30%)"
            severity = "Severe"
            heart_risk_level = "High Screening Flag"
            badge_color = "#ef4444"
            urgency = "Expedited Physician Review"
            prognosis = (
                "Estimated systolic function falls in the severely reduced range. "
                "Expedited review by a qualified cardiologist with confirmatory "
                "imaging is advised."
            )
            recommendation = (
                "Automated screening prototype only — not a treatment directive. "
                "Seek prompt physician evaluation and formal diagnostic assessment."
            )

        return {
            "category": category,
            "phenotype": phenotype,
            "severity": severity,
            "heart_risk_level": heart_risk_level,
            "badge_color": badge_color,
            "urgency": urgency,
            "prognosis": prognosis,
            "recommendation": recommendation,
        }

    @staticmethod
    def assess_explanation_fidelity(
        iou_ed: Optional[float] = None,
        iou_es: Optional[float] = None,
        pointing_hit: Optional[bool] = None,
        energy_fraction: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate anatomical explanation alignment when ground-truth endocardial
        tracings are provided. Omits unverified warning text during live uploads
        without tracings.
        """
        if iou_ed is None or iou_es is None:
            return {
                "fidelity_level": "Not Computed",
                "confidence_score": "N/A",
                "badge_color": "#64748b",
                "interpretation": "",
                "spurious_attention_warning": False,
            }

        mean_iou = (iou_ed + iou_es) / 2.0

        if mean_iou >= 0.40:
            fidelity_level = "High Anatomical Fidelity"
            badge_color = "#10b981"
            interpretation = (
                f"Model spatiotemporal attention aligns strongly with the expert Left Ventricle "
                f"endocardial contour (Mean IoU = {mean_iou:.3f}, ED = {iou_ed:.3f}, ES = {iou_es:.3f})."
            )
            spurious_warning = False
        elif mean_iou >= 0.25:
            fidelity_level = "Moderate Anatomical Fidelity"
            badge_color = "#f59e0b"
            interpretation = (
                f"Model attention partially overlaps the LV contour with minor peripheral "
                f"spillover (Mean IoU = {mean_iou:.3f}, ED = {iou_ed:.3f}, ES = {iou_es:.3f})."
            )
            spurious_warning = False
        else:
            fidelity_level = "Low Anatomical Fidelity"
            badge_color = "#ef4444"
            interpretation = (
                f"Low spatial overlap between saliency focus and ground-truth LV contour "
                f"(Mean IoU = {mean_iou:.3f}). Verify image quality and manual tracing."
            )
            spurious_warning = True

        return {
            "fidelity_level": fidelity_level,
            "mean_iou": round(mean_iou, 4),
            "iou_ed": round(iou_ed, 4),
            "iou_es": round(iou_es, 4),
            "badge_color": badge_color,
            "interpretation": interpretation,
            "spurious_attention_warning": spurious_warning,
            "pointing_game_hit": pointing_hit,
            "energy_fraction": round(energy_fraction, 4) if energy_fraction is not None else None,
        }

    def generate_report(
        self,
        patient_id: str,
        predicted_ef: float,
        true_ef: Optional[float] = None,
        gender: Optional[str] = None,
        heart_rate_bpm: Optional[float] = None,
        ed_frame: Optional[int] = None,
        es_frame: Optional[int] = None,
        iou_ed: Optional[float] = None,
        iou_es: Optional[float] = None,
        pointing_hit: Optional[bool] = None,
        energy_fraction: Optional[float] = None,
        degradation_applied: Optional[str] = None,
        quality_warning: bool = False,
        quality_reason: Optional[str] = None,
        calibrated_lvef: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Generate a research-safe, structured screening report with empirical
        uncertainty context and explicit abstention when input QC fails.
        """
        classification = self.classify_lvef(predicted_ef, gender)
        xai_fidelity = self.assess_explanation_fidelity(
            iou_ed, iou_es, pointing_hit, energy_fraction
        )

        # Research-screening review flags (non-prescriptive)
        clinical_alerts: List[str] = []
        if quality_warning:
            abstention_msg = (
                "ABSTENTION (LOW-QUALITY INPUT): "
                + (
                    quality_reason
                    or "Input failed ultrasound sector/contrast/motion quality checks."
                )
                + " Do not rely on automated estimates or anatomical labels; perform manual clinician review."
            )
            clinical_alerts.append(abstention_msg)
        if predicted_ef < 35.0:
            clinical_alerts.append(
                "SCREENING FLAG (<35%): Estimated LVEF is below 35%. This automated "
                "screening prototype is not a treatment directive; confirmatory imaging "
                "and qualified physician review are advised."
            )
        if predicted_ef < 30.0:
            clinical_alerts.append(
                "PRIORITY REVIEW (<30%): Estimated LVEF is in the severely reduced range. "
                "Expedited physician evaluation with formal clinical quantification is suggested."
            )
        if xai_fidelity.get("spurious_attention_warning", False):
            clinical_alerts.append(
                "CAUTION: Explanation alignment with ground-truth LV mask is low (IoU < 0.25). "
                "Verify image quality and manual biplane Simpson's measurement."
            )
        if degradation_applied:
            clinical_alerts.append(
                f"STRESS TEST ACTIVE: Video analyzed under simulated ultrasound degradation ({degradation_applied})."
            )

        error_context = (
            f"Empirical benchmark context (EchoNet-Dynamic held-out TEST, N=1,277): "
            f"approx. ±{EMPIRICAL_TEST_MAE_PCT:.1f}% Test MAE, "
            f"95% Bland-Altman LoA {EMPIRICAL_TEST_LOA_LOW_PCT:+.1f}% to {EMPIRICAL_TEST_LOA_HIGH_PCT:+.1f}%."
        )
        disclaimer = (
            "Notice: Automated research-screening prototype only — not a medical diagnosis "
            "or treatment directive. All outputs require qualified physician review."
        )

        narrative_parts: List[str] = []
        if quality_warning:
            narrative_parts.append(
                "Quality-gate abstention active: this input failed basic ultrasound sector, "
                "contrast, or temporal-motion checks, so automated region labeling is withheld "
                "and numeric outputs should be treated as unverified."
            )
        else:
            narrative_parts.append(
                f"Automated screening assessment for Study {patient_id} estimates a "
                f"Left Ventricular Ejection Fraction (LVEF) of {predicted_ef:.1f}%, "
                f"falling within '{classification['category']}' ({classification['phenotype']})."
            )
            if calibrated_lvef is not None:
                narrative_parts.append(
                    f"VAL-calibrated LVEF estimate: {calibrated_lvef:.1f}%."
                )

        if true_ef is not None:
            err = abs(predicted_ef - true_ef)
            narrative_parts.append(
                f"Comparison with the reference baseline ({true_ef:.1f}%) shows an absolute "
                f"error of {err:.1f}%."
            )

        if ed_frame is not None and es_frame is not None:
            cycle_frames = abs(es_frame - ed_frame) * 2
            narrative_parts.append(
                f"Cardiac cycle analysis identified End-Diastole at frame {ed_frame} "
                f"and End-Systole at frame {es_frame} (~{cycle_frames} frames/cycle)."
            )

        if not quality_warning:
            narrative_parts.append(classification["prognosis"])
        if xai_fidelity["interpretation"]:
            narrative_parts.append(xai_fidelity["interpretation"])
        narrative_parts.append(error_context)
        narrative_parts.append(disclaimer)

        full_narrative = " ".join(narrative_parts)

        markdown_lines = [
            "### Echocardiography Research-Screening Summary",
            f"**Study ID:** `{patient_id}` | **Estimated LVEF (4-Clip):** **{predicted_ef:.1f}%**",
            f"- **Reference Band:** <span style='color:{classification['badge_color']};font-weight:bold;'>{classification['category']}</span>",
            f"- **Range Label:** {classification['phenotype']}",
            f"- **Review Priority:** {classification['urgency']}",
        ]
        if calibrated_lvef is not None:
            markdown_lines.append(f"- **VAL-Calibrated LVEF:** {calibrated_lvef:.1f}%")
        if quality_warning:
            markdown_lines.append("- **Input Quality Gate:** ABSTAINED (Low-quality / unverified input)")
        if true_ef is not None:
            markdown_lines.append(
                f"- **Reference Ground Truth:** {true_ef:.1f}% (Absolute Error: {abs(predicted_ef - true_ef):.1f}%)"
            )
        if xai_fidelity.get("mean_iou") is not None:
            markdown_lines.append(
                f"- **Mean Anatomical IoU:** {xai_fidelity['mean_iou']:.3f} "
                f"(ED: {xai_fidelity['iou_ed']:.3f}, ES: {xai_fidelity['iou_es']:.3f})"
            )

        if clinical_alerts:
            markdown_lines.append("\n**Screening Review Flags:**")
            for alert in clinical_alerts:
                markdown_lines.append(f"> {alert}")

        markdown_lines.append(f"\n**Summary:**\n{full_narrative}")

        return {
            "patient_id": patient_id,
            "predicted_lvef": round(predicted_ef, 1),
            "calibrated_lvef": round(calibrated_lvef, 1) if calibrated_lvef is not None else None,
            "true_lvef": round(true_ef, 1) if true_ef is not None else None,
            "quality_warning": bool(quality_warning),
            "quality_reason": quality_reason,
            "empirical_error_context": {
                "test_mae_pct": EMPIRICAL_TEST_MAE_PCT,
                "loa_low_pct": EMPIRICAL_TEST_LOA_LOW_PCT,
                "loa_high_pct": EMPIRICAL_TEST_LOA_HIGH_PCT,
                "summary": error_context,
            },
            "disclaimer": disclaimer,
            "classification": classification,
            "fidelity": xai_fidelity,
            "clinical_alerts": clinical_alerts,
            "narrative": full_narrative,
            "markdown_report": "\n".join(markdown_lines),
        }
