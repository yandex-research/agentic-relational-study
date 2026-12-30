import {appendFileSync, mkdirSync, mkdtempSync, writeFileSync} from "node:fs";
import {join} from "node:path";
import {fileURLToPath} from "node:url";

const defaultRoot = fileURLToPath(new URL("../traces/", import.meta.url));
const redact = value => value
  .replace(/\b(Bearer|Basic)\s+[\w.+=/-]+/gi, "$1 [redacted]")
  .replace(/(\b(?:[\w-]*api[_-]?key|[\w-]*token|password|authorization)\b["']?\s*[:=]\s*["']?)[^"'\s,;]+/gi, "$1[redacted]")
  .replace(/\b(?:sk-|gh[pousr]_|github_pat_)[a-zA-Z0-9_-]{12,}/g, "[redacted]");
const sanitize = (key, value) => typeof value === "string" ? redact(value) : value;
const lifecycle = new Set(["agent_start","agent_end","agent_settled","turn_start","turn_end",
  "auto_retry_start","auto_retry_end","compaction_start","compaction_end","thinking_level_changed"]);

export function createTrace(route, root = defaultRoot) {
  mkdirSync(root, {recursive:true, mode:0o700});
  const dir = mkdtempSync(join(root, new Date().toISOString().replaceAll(":","-")+"-"+route+"-"));
  const events = join(dir, "events.jsonl"), timeline = join(dir, "timeline.tsv");
  writeFileSync(events, "", {flag:"wx",mode:0o600});
  writeFileSync(timeline, "utc\telapsed_ms\tevent\tduration_ms\tdetail\n", {flag:"wx",mode:0o600});
  const started = performance.now();
  let closed = false;
  function record(type, fields = {}, detail = "") {
    if (closed) return;
    const utc = new Date().toISOString(), elapsedMs = Math.round(performance.now()-started);
    appendFileSync(events, JSON.stringify({utc,elapsedMs,type,...fields},sanitize)+"\n");
    const line = redact(detail).replace(/[\x00-\x1f\x7f\s]+/g," ").trim().slice(0,200);
    appendFileSync(timeline,[utc,elapsedMs,type,fields.durationMs ?? "",line].join("\t")+"\n");
  }
  function listen(event) {
    const {type, message} = event;
    if (type === "message_end" && ["user","assistant"].includes(message.role)) {
      // Only public text blocks and usage. Never serialize whole SDK messages.
      const {role,content,usage,stopReason,errorMessage} = message;
      const text = typeof content === "string" ? content :
        content.filter(b=>b.type==="text").map(b=>b.text).join("\n");
      const tokens = usage && {input:usage.input,output:usage.output,cacheRead:usage.cacheRead,
        cacheWrite:usage.cacheWrite,total:usage.totalTokens};
      record(role,{text,tokens,stopReason,errorMessage},errorMessage || text || stopReason || "");
    } else if (lifecycle.has(type)) {
      const {attempt,maxAttempts,delayMs,reason,aborted,success,willRetry,level} = event;
      const error = event.errorMessage || event.finalError;
      record(type,{attempt,maxAttempts,delayMs,reason,aborted,success,willRetry,level,error},
        error || reason || level || (aborted ? "aborted" : ""));
    }
  }
  async function tool(id,name,args,invoke) {
    const label = name+" "+(args.command ?? args.path ?? "");
    record("tool_start",{id,name,args},label);
    const start = performance.now();
    const duration = () => Math.round(performance.now()-start);
    let result;
    try {
      result = await invoke();
    } catch (error) {
      record("tool_error",{id,name,durationMs:duration(),error:String(error)},label+" | "+String(error));
      throw error;
    }
    record("tool_end",{id,name,durationMs:duration(),output:result.content[0].text},label);
    return result;
  }
  return {dir,listen,tool,record,close(){record("session_close"); closed=true;}};
}
