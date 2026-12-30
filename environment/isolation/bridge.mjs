import {spawn} from "node:child_process";
import {readFileSync} from "node:fs";
import {homedir} from "node:os";
import {join} from "node:path";
import {createInterface} from "node:readline";
import {once} from "node:events";

const study = JSON.parse(readFileSync(new URL("../study.json", import.meta.url), "utf8"));
export const limits = Object.freeze({
  development: study.hoursPerAttempt * 3600000,
  evaluation: study.hoursPerEvaluationRun * 3600000,
});

function getLimit(phase, test, testLimitMs) {
  const limit = limits[phase];
  if (!Number.isSafeInteger(limit) || limit <= 0 || limit > 2147483647)
    throw Error("Invalid phase or wall time in study.json");
  if (testLimitMs === undefined) return limit;
  if (test !== true || !Number.isSafeInteger(testLimitMs) || testLimitMs <= 0 || testLimitMs > limit)
    throw Error("Only synthetic tests may shorten the deadline");
  return testLimitMs;
}

function networkRules() {
  const file = join(homedir(), ".config", "agentic-relational-study", "network.json");
  try {
    return JSON.parse(readFileSync(file, "utf8"));
  } catch (error) {
    if (error.code === "ENOENT") return {};
    throw error;
  }
}

// Bundle the trusted modules for the host bootstrap and private init process.
const source = name => readFileSync(new URL(name, import.meta.url), "utf8");
const program = [
  "import types, sys",
  "sys.modules['internet'] = types.ModuleType('internet')",
  `exec(${JSON.stringify(source("internet.py"))}, vars(sys.modules['internet']))`,
  "sys.modules['devproc'] = types.ModuleType('devproc')",
  `exec(${JSON.stringify(source("devproc.py"))}, vars(sys.modules['devproc']))`,
  source("remote.py")
].join("\n");
// Only this constant bootstrap goes through the host shell. All data travels over stdin.
const bootstrap = `/usr/bin/python3 -I -S -c 'import json,sys; config,source=json.loads(sys.stdin.buffer.readline()); exec(compile(source,"worker","exec")); start(config,source)'`;

export async function connect(host, {test=false, gpu, input, testLimitMs, argv, keepFixture=false, onReady}) {
  if (host!=="gpu-host") throw Error("unknown host");
  const phase = argv === undefined ? "development" : "evaluation";
  const limitMs = getLimit(phase, test, testLimitMs);
  if (typeof test !== "boolean" || (!test && (!Number.isInteger(gpu) || !input)))
    throw Error("GPU and input kit required");
  if (phase === "evaluation" && (!Array.isArray(argv) || !argv.length ||
      !argv.every(arg=>typeof arg==="string" && !arg.includes("\0")) || !argv[0]))
    throw Error("Expected an evaluation command");
  const config = {phase,limitMs,test,gpu,input,argv,seed:study.evaluationSeed,keepFixture};
  if (phase === "development" && !input?.includes("/kits/single-")) {
    config.network = networkRules();
  }
  const child = spawn("/usr/bin/ssh", ["-T", "-a", "-x", "-oBatchMode=yes",
    "-oClearAllForwardings=yes", "-oConnectTimeout=12", "-oServerAliveInterval=20",
    "-oServerAliveCountMax=3", host, bootstrap], {stdio:["pipe","pipe","pipe"]});
  const done = once(child, "close");
  const lines = createInterface({input:child.stdout, crlfDelay:Infinity})[Symbol.asyncIterator]();
  let errors = "", stopped = false;
  child.stderr.setEncoding("utf8").on("data", s => {errors = (errors + s).slice(-4096);});
  child.stdin.on("error", () => {child.kill();});
  async function close() {
    stopped = true;
    child.stdin.end();
    const timer = setTimeout(() => child.kill(), 5000);
    try { await done; } finally { clearTimeout(timer); }
  }
  async function get() {
    const line = await lines.next();
    if (line.done) {
      const [code] = await done;
      if (code === 124) throw Error(phase + " deadline exceeded");
      throw Error("sandbox unavailable " + errors);
    }
    const result = JSON.parse(line.value);
    if (result.error) throw Error(result.error);
    return result;
  }
  const startup = setTimeout(() => child.kill(), 30000);
  try {
    child.stdin.write(JSON.stringify([config,program]) + "\n");
    const info = await get();
    if (!info.base || info.limitMs !== limitMs || info.phase !== phase || !(await get()).ready)
      throw Error("worker setup failed");
    if (phase === "evaluation") onReady?.(info);
    // Both clocks exclude SSH, input mounting and sandbox initialization.
    const start = performance.now();
    child.stdin.write("start\n");
    if (phase === "evaluation") {
      clearTimeout(startup);
      try {
        const result = await get();
        if (!["timeout","completed","failed"].includes(result.status)) throw Error("Invalid run result");
        return {...result,info};
      } finally { await close(); }
    }
    if (!(await get()).started) throw Error("worker didn't start");
    let queue = Promise.resolve();
    function call(req, signal) {
      const current = queue.then(async () => {
        if (stopped || signal?.aborted || child.exitCode !== null) throw Error("sandbox closed");
        const stop = () => { void close(); };
        signal?.addEventListener("abort", stop, {once:true});
        try {
          child.stdin.write(JSON.stringify(req) + "\n");
          return await get();
        } finally { signal?.removeEventListener("abort", stop); }
      });
      queue = current.catch(() => {});
      return current;
    }
    return {call,close,info,start};
  } catch(e) { await close(); throw e; }
  finally {clearTimeout(startup);}
}

// One command produces all predictions. The scorer consumes them after this returns.
export async function runEvaluation({host,gpu,input,argv,test=false,testLimitMs,keepFixture=false,onReady}) {
  if (!argv) throw Error("Missing evaluation command");
  return connect(host,{test,gpu,input,testLimitMs,argv,keepFixture,onReady});
}
