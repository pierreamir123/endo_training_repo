import type { Result } from "../api";

type Props = {
  hasCase: boolean;
  selectedToothCount: number;
  running: boolean;
  result: Result | null;
  reviewStatus?: string;
  mode: "analysis" | "annotation";
  annotationCount: number;
  traceCount: number;
  dirty: boolean;
  onOpenCase: () => void;
  onSelectTooth: () => void;
  onWork: () => void;
  onReview: () => void;
  onSave: () => void;
};

/** Step state is derived from the live case and run, so it cannot drift from them. */
export default function WorkflowStack(props: Props) {
  const { hasCase, selectedToothCount, running, result, reviewStatus, mode, annotationCount, traceCount, dirty } = props;
  const step = !hasCase ? 0 : !selectedToothCount ? 1 : running ? 3 : result && reviewStatus !== "reviewed" ? 4 : result?.review_status === "reviewed" ? 5 : 2;
  return <details className="workflow-stack" open>
    <summary>Case workflow <span>{dirty ? "Unsaved changes" : hasCase ? (selectedToothCount ? "Tooth selected" : "Select a tooth") : "Open an X-ray"}</span></summary>
    <ol>
      <li className={!hasCase ? "current" : "done"} aria-current={step === 0 ? "step" : undefined}><button onClick={props.onOpenCase}>Open case</button><small>{hasCase ? "Image loaded" : "DICOM, JPEG or PNG"}</small></li>
      <li className={hasCase && !selectedToothCount ? "current" : selectedToothCount ? "done" : ""} aria-current={step === 1 ? "step" : undefined}><button disabled={!hasCase} onClick={props.onSelectTooth}>Select tooth</button><small>{selectedToothCount ? `${selectedToothCount} selected` : "Choose one tooth"}</small></li>
      <li className={running ? "current" : result ? "done" : ""} aria-current={step === 2 || step === 3 ? "step" : undefined}><button disabled={!selectedToothCount} onClick={props.onWork}>{mode === "analysis" ? "Analyse" : "Annotate"}</button><small>{running ? "Agent working" : result ? `${result.canal_count} canals found · review` : mode === "analysis" ? "Run selected tooth" : "Trace canals and roots"}</small></li>
      <li className={result && reviewStatus !== "reviewed" ? "current" : reviewStatus === "reviewed" ? "done" : ""} aria-current={step === 4 ? "step" : undefined}><button disabled={!result} onClick={props.onReview}>Review</button><small>{reviewStatus === "reviewed" ? "Reviewed" : result ? "Clinician review needed" : "Check traces and masks"}</small></li>
      <li className={dirty ? "current" : ""} aria-current={dirty ? "step" : undefined}><button disabled={!hasCase} onClick={props.onSave}>{dirty ? "Save changes" : "Your annotations"}</button><small>{annotationCount} image marks · {traceCount} canal traces{dirty ? " · unsaved" : ""}</small></li>
    </ol>
  </details>;
}
