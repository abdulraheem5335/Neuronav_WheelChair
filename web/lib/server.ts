import path from "node:path";

/** The MVP folder. The website lives in <mvp>/web. */
export const MVP = process.env.NEURONAV_MVP ?? path.resolve(process.cwd(), "..");
export const GAZEBO = path.join(MVP, "outputs", "gazebo");
export const LIVE = path.join(GAZEBO, "live");
