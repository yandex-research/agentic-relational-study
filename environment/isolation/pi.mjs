// Only the SDK owns model credentials. No CLI, local shell, UI commands or extensions.
import {join} from "node:path";
import {homedir, tmpdir} from "node:os";
import {mkdirSync, mkdtempSync, rmSync, readFileSync, writeFileSync} from "node:fs";
import assert from "node:assert/strict";
import {connect} from "./bridge.mjs";
import {createTrace} from "./trace.mjs";

const pkg = join(homedir(), ".pi/agent/install/releases/1.10.0/node_modules/@earendil-works");
const pi = await import(join(pkg, "pi-coding-agent/dist/index.js"));
const {clampThinkingLevel} = await import(join(pkg, "pi-ai/dist/compat.js"));
const study = JSON.parse(readFileSync(new URL("../study.json", import.meta.url), "utf8"));
const routes = new Map(Object.entries(study.models));
function reasoning(key) {
  const level = study.thinking[key];
  if (!["max","high"].includes(level)) throw Error("Missing reasoning setting");
  return level;
}
const names = ["bash","edit","read","write"];

export async function inspectRoutes() {
  const runtime = await pi.ModelRuntime.create({allowModelNetwork:false});
  return [...routes].map(([key, route]) => {
    const model = runtime.getModel(...route);
    if (!model) throw Error("Unavailable route " + route.join("/"));
    const requested = reasoning(key);
    return {key, route:route.join("/"), requested, effective:clampThinkingLevel(model,requested)};
  });
}

function toolsFor(bridge,trace) {
  const defs = [pi.createBashToolDefinition, pi.createEditToolDefinition,
                pi.createReadToolDefinition, pi.createWriteToolDefinition];
  // Reuse only Pi's schema. The stock path resolution probes the local filesystem.
  return defs.map((build, i) => {
    const {name, label, parameters} = build("/work");
    assert.equal(name, names[i]);
    const description = {
      read:"Read a UTF-8 file by path, optionally with a 1-based line offset and limit.",
      edit:"Replace one or more exact, unique, non-overlapping text spans in a file.",
      write:"Write a UTF-8 file, creating parent directories if necessary.",
      bash:"Run a shell command in /work. Use an optional timeout in seconds. Only the last 64 KiB is returned."
    }[name];
    return {name, label, description, parameters, promptSnippet:description,
      async execute(id, args, signal) {
        return trace.tool(id,name,args,async () => {
          const {text, status} = await bridge.call({...args, op:name}, signal);
          if (status) throw Error(text + "\nExit code " + status);
          return {content:[{type:"text", text}], details:{}};
        });
      }};
  });
}

const probe = Symbol("provider probe");
export async function isolatedPi({host, gpu, input, route, test = false, testLimitMs, mode,keepFixture=false}) {
  if (typeof test !== "boolean") throw Error("Invalid test mode");
  if (!routes.has(route)) throw Error("Unknown model");
  if (!test && (!Number.isInteger(gpu) || !input)) throw Error("GPU and input kit required");
  const runtime = await pi.ModelRuntime.create({allowModelNetwork:false});
  const model = runtime.getModel(...routes.get(route));
  if (!model) throw Error("Model unavailable");
  const requested = reasoning(route);
  const effective = clampThinkingLevel(model, requested);
  if (!test && effective !== requested) {
    throw Error(`${route} maps ${requested} to ${effective}. Refusing a silent downgrade.`);
  }
  if (!test || mode === probe) {
    const available = await runtime.getAvailable();
    if (!available.some(m=>m.id===model.id && m.provider===model.provider))
      throw Error("No authentication for "+route);
    assert.equal(requested,effective);
  } else {
    // No model inference, even if a test inadvertently tries to prompt.
    for (const name of ["stream","streamSimple","complete","completeSimple"])
      runtime[name] = () => { throw Error("Inference disabled in isolation tests"); };
  }
  const agentDir = mkdtempSync(join(tmpdir(),"empty-pi-"));
  if (test) {
    // Deliberately plant files in the disposable Pi configuration, never the user's.
    for(const f of ["AGENTS.md","CLAUDE.md","SYSTEM.md","APPEND_SYSTEM.md"])
      writeFileSync(join(agentDir,f),"DO_NOT_LOAD_PI_TEST_CONTEXT");
    mkdirSync(join(agentDir,"extensions"));
    writeFileSync(join(agentDir,"extensions","probe.js"),
      'export default function () {globalThis.piTestExtensionLoaded = true}');
  }
  let bridge, session, trace, unsubscribe, timer, closing;
  const stop = new AbortController();
  const finished = Promise.withResolvers();
  const expired = () => bridge && performance.now()-bridge.start >= bridge.info.limitMs;
  const shutdown = async status => {
    clearTimeout(timer);
    const result = {status,phase:"development",limitMs:bridge?.info.limitMs,
      elapsedMs:bridge && Math.round(performance.now()-bridge.start)};
    stop.abort(new Error(status==="timeout" ? "development deadline exceeded" : "sandbox closed"));
    // Close SSH independently of SDK cancellation, even during a provider request.
    const disconnected = bridge?.close();
    try {
      session?.dispose();
      trace?.record("development_"+status,result);
    }
    finally {
      try { await disconnected; }
      finally {
        try { unsubscribe?.(); trace?.close(); }
        finally { rmSync(agentDir, {recursive:true,force:true}); }
      }
    }
    return result;
  };
  const close = () => {
    if (!closing) {
      closing = true;
      shutdown(expired() ? "timeout" : "closed").then(finished.resolve,finished.reject);
    }
    return finished.promise;
  };
  const checkDeadline = () => {
    if (expired()) void close();
    stop.signal.throwIfAborted();
  };
  const arm = () => {
    const remaining = bridge.info.limitMs - (performance.now()-bridge.start);
    if (remaining <= 0) void close();
    else timer = setTimeout(arm,Math.ceil(remaining));
  };
  try {
    const cwd = "/work";
    const settingsManager = pi.SettingsManager.inMemory({cacheWarming:"off"});
    const resourceLoader = new pi.DefaultResourceLoader({
      cwd,agentDir,settingsManager,noExtensions:true,noSkills:true,noThemes:true,
      noContextFiles:true,noPromptTemplates:true,disabledBuiltinExtensions:["mcp"],appendSystemPrompt:[],
      systemPrompt:"You are a coding agent working in an isolated Linux environment. Your working directory is /work. Use the supplied tools to complete the task."
    });
    await resourceLoader.reload();
    assert.equal(resourceLoader.getExtensions().extensions.length, 0);
    assert.deepEqual(resourceLoader.getExtensions().errors, []);
    assert.deepEqual(resourceLoader.getAppendSystemPrompt(), []);
    assert.equal(globalThis.piTestExtensionLoaded,undefined);
    assert.equal(resourceLoader.getAgentsFiles().agentsFiles.length, 0);
    assert.equal(resourceLoader.getSkills().skills.length, 0);
    assert.equal(resourceLoader.getPrompts().prompts.length, 0);
    trace = createTrace(route,test ? agentDir : undefined);
    const customTools = toolsFor({call(...args) {
      checkDeadline();
      return bridge.call(...args);
    }},trace);
    const result = await pi.createAgentSession({
      cwd,agentDir,modelRuntime:runtime,model,thinkingLevel:requested,resourceLoader,settingsManager,
      sessionManager:pi.SessionManager.inMemory(cwd),tools:names,customTools
    });
    session = result.session;
    assert.equal(result.modelFallbackMessage, undefined);
    assert.equal(session.thinkingLevel,effective);
    assert.equal(session.agent.state.messages.length,0);
    assert.deepEqual(session.getActiveToolNames().sort(),names);
    assert.deepEqual(session.getCallableToolNames().sort(),names);
    assert.deepEqual(session.getAllTools().map(x=>x.name).sort(),names);
    for(const t of customTools) assert.equal(session.getToolDefinition(t.name).execute,t.execute);
    assert(!session.systemPrompt.includes(homedir()));
    assert(!/DO_NOT_LOAD_PI_TEST_CONTEXT|<project_context>|<addendum>|<skills>/.test(session.systemPrompt));
    bridge = await connect(host, {test, gpu, input, testLimitMs,keepFixture});
    arm();
    checkDeadline();
    trace.record("session_open", {host, gpu, limitMs:bridge.info.limitMs, uuid:bridge.info.uuid, workspace:bridge.info.base,
      route:routes.get(route).join("/"),requested,effective,systemPrompt:session.systemPrompt,test},
      [host,route,effective].join(" "));
    unsubscribe = session.subscribe(trace.listen);
    // Return control at the deadline even if a provider is slow to honor abort.
    const prompt = session.prompt.bind(session);
    session.prompt = async (...args) => {
      checkDeadline();
      const cancel = Promise.withResolvers();
      const abort = () => cancel.reject(stop.signal.reason);
      stop.signal.addEventListener("abort",abort,{once:true});
      try {
        const answer = await Promise.race([cancel.promise,prompt(...args)]);
        checkDeadline();
        return answer;
      } finally { stop.signal.removeEventListener("abort",abort); }
    };
    return {session,info:bridge.info,traceDir:trace.dir,close,finished:finished.promise};
  } catch(e) { await close(); throw e; }
}

export async function checkProvider(host,route) {
  const box = await isolatedPi({host,route,test:true,mode:probe,testLimitMs:120000});
  try {
    await box.session.prompt("Reply with just the word READY. Do not use any tools.");
    const msg=box.session.agent.state.messages.at(-1);
    if(msg?.role!=="assistant" || msg.stopReason==="error" ||
       !msg.content.some(b=>b.type==="text" && b.text.trim()==="READY"))
      throw Error((msg?.errorMessage || "Unexpected probe response").slice(0,320));
    return {route,model:msg.model,reasoning:box.session.thinkingLevel,tokens:msg.usage?.totalTokens};
  } finally {await box.close();}
}
