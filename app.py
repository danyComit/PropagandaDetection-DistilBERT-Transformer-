from __future__ import annotations

from pathlib import Path

import gradio as gr

from src.inference import PropagandaPredictor


MODEL_ROOT = Path("outputs/distilbert-base-uncased/models/transformer")
predictor = PropagandaPredictor(MODEL_ROOT)


def classify_text(text: str):
    result = predictor.predict(text)
    label = result["label"]
    confidence_pct = result["confidence"] * 100

    if label == "Propaganda":
        verdict = "Potential propaganda detected"
        accent = "#f5f5f5"
        border = "rgba(255, 255, 255, 0.18)"
        glow = "rgba(255, 255, 255, 0.10)"
    else:
        verdict = "Likely non-propaganda"
        accent = "#ffffff"
        border = "rgba(255, 255, 255, 0.18)"
        glow = "rgba(255, 255, 255, 0.10)"

    summary_html = f"""
    <div style="background: linear-gradient(180deg, rgba(11,16,25,0.98), rgba(16,22,34,0.98)); border: 1px solid {border}; border-radius: 20px; padding: 22px; box-shadow: 0 0 0 1px rgba(255,255,255,0.03), 0 20px 45px rgba(0,0,0,0.35), 0 0 35px {glow};">
      <div style="display: inline-flex; align-items: center; gap: 8px; border: 1px solid {border}; color: {accent}; border-radius: 999px; padding: 6px 11px; font-size: 11px; text-transform: uppercase; letter-spacing: 0.18em; margin-bottom: 14px;">Inference Result</div>
      <div style="display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap;">
        <div>
          <div style="font-size: 30px; font-weight: 700; color: {accent}; line-height: 1.1; font-family: 'SF Mono', 'Menlo', monospace;">{label}</div>
          <div style="font-size: 14px; color: #a8b3c7; margin-top: 6px;">{verdict}</div>
        </div>
        <div style="min-width: 220px;">
          <div style="display: flex; justify-content: space-between; font-size: 11px; color: #7f8ba3; text-transform: uppercase; letter-spacing: 0.16em; margin-bottom: 8px;">
            <span>Confidence</span>
            <span>{confidence_pct:.2f}%</span>
          </div>
          <div style="height: 10px; background: rgba(255,255,255,0.06); border-radius: 999px; overflow: hidden; border: 1px solid rgba(255,255,255,0.06);">
            <div style="width: {confidence_pct:.2f}%; height: 100%; background: linear-gradient(90deg, #ffffff, #9a9a9a); box-shadow: 0 0 20px {glow};"></div>
          </div>
        </div>
      </div>
      <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-top: 18px;">
        <div style="background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.06); border-radius: 14px; padding: 14px;">
          <div style="font-size: 11px; letter-spacing: 0.12em; text-transform: uppercase; color: #7f8ba3; margin-bottom: 6px;">Loaded Checkpoint</div>
          <div style="font-size: 12px; color: #dbe5f5; word-break: break-word; font-family: 'SF Mono', 'Menlo', monospace;">{result['checkpoint_dir']}</div>
        </div>
        <div style="background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.06); border-radius: 14px; padding: 14px;">
          <div style="font-size: 11px; letter-spacing: 0.12em; text-transform: uppercase; color: #7f8ba3; margin-bottom: 6px;">Inference Device</div>
          <div style="font-size: 13px; color: #dbe5f5; font-family: 'SF Mono', 'Menlo', monospace;">{result['device']}</div>
        </div>
      </div>
    </div>
    """

    chart_data = result["probabilities"]
    return summary_html, chart_data


custom_css = """
body, .gradio-container {
  background:
    radial-gradient(circle at 20% 10%, rgba(255, 255, 255, 0.08), transparent 22%),
    radial-gradient(circle at 80% 0%, rgba(255, 255, 255, 0.05), transparent 18%),
    linear-gradient(180deg, #020202 0%, #080808 45%, #0d0d0d 100%);
  font-family: "IBM Plex Sans", "Segoe UI", sans-serif;
  color: #f0f0f0;
}
.gradio-container {
  max-width: 1120px !important;
  padding-top: 24px !important;
}
.hero {
  padding: 34px 36px;
  border-radius: 24px;
  background:
    linear-gradient(135deg, rgba(5, 5, 5, 0.98), rgba(18, 18, 18, 0.97)),
    radial-gradient(circle at top right, rgba(255, 255, 255, 0.08), transparent 24%);
  color: #ffffff;
  box-shadow: 0 18px 50px rgba(0, 0, 0, 0.32);
  border: 1px solid rgba(255, 255, 255, 0.12);
  margin-bottom: 18px;
}
.hero h1 {
  margin: 0 0 8px 0;
  font-size: 42px;
  line-height: 1.05;
  letter-spacing: -0.03em;
  font-family: "IBM Plex Mono", "SF Mono", monospace;
}
.hero p {
  margin: 0;
  font-size: 17px;
  line-height: 1.5;
  color: #bbbbbb;
  max-width: 720px;
}
.panel {
  border: 1px solid rgba(255, 255, 255, 0.10);
  border-radius: 22px;
  background: rgba(14, 14, 14, 0.88);
  box-shadow: 0 18px 44px rgba(0, 0, 0, 0.22);
  backdrop-filter: blur(10px);
}
#input-card, #output-card {
  border: none !important;
  background: transparent !important;
  box-shadow: none !important;
}
#input-card textarea {
  background: rgba(5, 5, 5, 0.96) !important;
  color: #ffffff !important;
  border: 1px solid rgba(255, 255, 255, 0.12) !important;
  border-radius: 18px !important;
  font-size: 17px !important;
  line-height: 1.6 !important;
  font-family: "IBM Plex Sans", "Segoe UI", sans-serif !important;
  box-shadow: inset 0 0 0 1px rgba(255,255,255,0.02);
}
#input-card textarea::placeholder {
  color: #7e7e7e !important;
}
#input-card label, #output-card label {
  color: #b5b5b5 !important;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  font-size: 12px !important;
}
#analyze-btn {
  border: none !important;
  border-radius: 16px !important;
  background: linear-gradient(135deg, #ffffff, #a8a8a8) !important;
  color: #0a0a0a !important;
  font-size: 16px !important;
  padding: 14px 18px !important;
  font-family: "IBM Plex Mono", "SF Mono", monospace !important;
  box-shadow: 0 14px 30px rgba(255, 255, 255, 0.12);
}
#analyze-btn:hover {
  filter: brightness(1.05);
}
#tips {
  background: rgba(255, 255, 255, 0.03);
  border: 1px solid rgba(255,255,255,0.06);
  border-radius: 18px;
  padding: 16px 18px;
}
#tips h3 {
  margin: 0 0 10px 0;
  font-size: 16px;
  color: #f1f1f1;
  font-family: "IBM Plex Mono", "SF Mono", monospace;
}
#tips ul {
  margin: 0;
  padding-left: 18px;
  color: #b0b0b0;
}
.gr-label {
  background: rgba(12, 12, 12, 0.9) !important;
  border: 1px solid rgba(255,255,255,0.06) !important;
  border-radius: 18px !important;
}
.gr-label span, .gr-label div {
  color: #f5f5f5 !important;
}
"""


with gr.Blocks(css=custom_css, title="Propaganda Detector") as demo:
    gr.HTML(
        """
        <div class="hero">
          <h1>Propaganda Detection Studio</h1>
          <p>Paste a sentence or paragraph and review how the fine-tuned DistilBERT checkpoint classifies it, complete with a confidence score and probability breakdown.</p>
        </div>
        """
    )

    with gr.Row():
        with gr.Column(scale=3, elem_classes=["panel"], elem_id="input-card"):
            text_input = gr.Textbox(
                label="Input Text",
                lines=10,
                placeholder="Type or paste a headline, social post, article paragraph, or campaign message here...",
            )
            submit_btn = gr.Button("Analyze Text", variant="primary", elem_id="analyze-btn")
            gr.Examples(
                examples=[
                    ["Only fools would disagree with this obvious truth."],
                    ["The quarterly report shows a 4 percent increase in sales."],
                    ["They are trying to destroy everything you care about."],
                ],
                inputs=text_input,
            )
            gr.HTML(
                """
                <div id="tips">
                  <h3>What This Demo Shows</h3>
                  <ul>
                    <li>The model predicts whether the text resembles propaganda.</li>
                    <li>Confidence reflects how strongly the checkpoint prefers the predicted class.</li>
                    <li>The result is best used as a screening signal, not a final human judgment.</li>
                  </ul>
                </div>
                """
            )
        with gr.Column(scale=2, elem_classes=["panel"], elem_id="output-card"):
            summary_output = gr.HTML(label="Model Verdict")
            chart_output = gr.Label(label="Class Probabilities")

    submit_btn.click(fn=classify_text, inputs=text_input, outputs=[summary_output, chart_output])
    text_input.submit(fn=classify_text, inputs=text_input, outputs=[summary_output, chart_output])


if __name__ == "__main__":
    demo.launch()
