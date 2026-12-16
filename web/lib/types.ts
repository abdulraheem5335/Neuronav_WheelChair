export type Branch = "L" | "S" | "R";
export type Junction = { index: number; centre: [number, number]; heading: number; branches: Branch[]; target: Branch };
export type Route = { cell: number; start: [number, number]; finish: [number, number]; start_heading: number; junctions: Junction[] };
export type Votes = Record<string, number[]>;
export type Command = {
  kind: "command"; t: number; clock: string; junction: number; prompt: number | null; command: string | null;
  result: "ISSUED" | "WITHHELD"; reason: string; imagined: string; wanted: string; confidence: number; dist: number; votes: Votes | null;
};
export type LogEvent = { kind: "event"; t: number; clock: string; junction: number; text: string };
export type LogLine = Command | LogEvent;
export type Pose = { x: number; y: number; yaw: number };
/** t, x, y, yaw, speed */
export type TraceRow = [number, number, number, number, number];
export type Run = { subject: string; time: number; junction_acc: number; min_clearance_m: number; stops: number; route: Route; trace: TraceRow[]; commands: LogLine[] };
