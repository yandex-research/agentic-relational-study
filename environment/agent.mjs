// Start a single new Pi session. Its files stay outside the archived experiments.
import { readFileSync } from "node:fs";
import { inspectRoutes, isolatedPi } from "./isolation/pi.mjs";

const read = path => readFileSync(new URL("../" + path, import.meta.url), "utf8");

function sessionSpec(route, key) {
  const kits = "~/agentic-relational-study/kits/";
  if (key === undefined) {
    return { prompt: read("prompts/full-benchmark/agent.md"), input: kits + "models-v1/input" };
  }
  const tasks = JSON.parse(read("experiments/single-task/tasks.json"));
  if (route !== "astra" || !Object.hasOwn(tasks, key)) {
    throw Error("The single-task study requires Astra and one listed task.");
  }
  const [dataset, task] = key.split("/");
  const metric = tasks[key] === "AUROC" ? "AUROC" : "mean absolute error";
  const prompt = read("prompts/single-task/agent.md")
    .replace("{dataset}", dataset).replace("{task}", task).replace("{metric}", metric);
  return { prompt, input: kits + "single-v1-" + dataset + "-" + task + "/input" };
}

const [route, host, index, task, ...rest] = process.argv.slice(2);
if (route === "--check") {
  console.log(await inspectRoutes());
} else {
  if (route !== "astra" || host !== "gpu-host"
      || !/^\d+$/.test(index ?? "") || rest.length) {
    throw Error("Usage: node environment/agent.mjs astra HOST GPU [DATASET/TASK]");
  }
  const { prompt, input } = sessionSpec(route, task);
  const box = await isolatedPi({ route, host, gpu: Number(index), input });
  console.log("Trace", box.traceDir, "Remote workspace", box.info.base);
  try {
    if (box.info.offline !== Boolean(task)) throw Error("Unexpected network setting");
    await box.session.prompt(prompt);
    const last = box.session.agent.state.messages.at(-1);
    if (last?.role !== "assistant" || ["error", "aborted"].includes(last.stopReason)) {
      throw Error("The agent stopped early. Check the trace.");
    }
  } finally {
    console.log("Development", await box.close());
  }
}
