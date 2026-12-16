export const pct = (v: number, digits = 0) => `${(100 * v).toFixed(digits)}%`;
/** Certainty of a log line, rounded the way the simulation words it. */
export const sure = (c: { confidence: number; result: string }) => `${c.result === "ISSUED" ? Math.round(100 * c.confidence) : Math.floor(100 * c.confidence)}%`;
export const METHOD: Record<string, string> = {
  ours: "NeuroNav", stop_decide: "Stop, then decide", vanacker: "Read once, on arrival", direct: "Direct steering, no camera",
};
export const MODEL: Record<string, string> = {
  all: "All six together", "CSP+LDA": "CSP + LDA", EEGNet: "EEGNet", ShallowConvNet: "ShallowConvNet", EEGTCNet: "EEG-TCNet", ATCNet: "ATCNet", TCFormer: "TCFormer",
};
