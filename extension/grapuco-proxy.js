#!/usr/bin/env node
/**
 * extension/grapuco-proxy.js
 * Local MCP stdio proxy for Grapuco HTTP API.
 *
 * VS Code extension connects via stdio (stdin/stdout).
 * This proxy forwards MCP messages to api.grapuco.com and pipes responses back.
 *
 * Flow:
 *   VS Code extension → stdio → this proxy → HTTP → api.grapuco.com/mcp
 */

const https = require("https");
const fs    = require("fs");
const path  = require("path");


function loadApiKey() {
  // Try .env in project root
  const envPath = path.join(__dirname, "..", ".env");
  if (fs.existsSync(envPath)) {
    const lines = fs.readFileSync(envPath, "utf8").split("\n");
    for (const line of lines) {
      const match = line.match(/^GRAPUCO_API_KEY\s*=\s*(.+)$/);
      if (match) return match[1].trim();
    }
  }
  // Fall back to environment variable
  if (process.env.GRAPUCO_API_KEY) return process.env.GRAPUCO_API_KEY;

  throw new Error("GRAPUCO_API_KEY not found in .env or environment variables");
}

const API_KEY  = loadApiKey();
const GRAPUCO_HOST = "api.grapuco.com";
const GRAPUCO_PATH = `/mcp?apiKey=${API_KEY}`;


function forwardToGrapuco(body) {
  return new Promise((resolve, reject) => {
    const payload = JSON.stringify(body);
    const options = {
      hostname: GRAPUCO_HOST,
      path:     GRAPUCO_PATH,
      method:   "POST",
      headers:  {
        "Content-Type":   "application/json",
        "Content-Length": Buffer.byteLength(payload),
        "Accept":         "application/json, text/event-stream",
      },
    };

    const req = https.request(options, (res) => {
      let data = "";
      res.on("data", (chunk) => (data += chunk));
      res.on("end", () => {
        try {
          resolve(JSON.parse(data));
        } catch {
          // Some MCP responses are SSE — extract JSON lines
          const lines = data.split("\n").filter((l) => l.startsWith("data:"));
          if (lines.length > 0) {
            try {
              resolve(JSON.parse(lines[lines.length - 1].slice(5).trim()));
            } catch {
              resolve({ error: "Failed to parse response", raw: data });
            }
          } else {
            resolve({ error: "Non-JSON response", raw: data });
          }
        }
      });
    });

    req.on("error", reject);
    req.write(payload);
    req.end();
  });
}


let buffer = "";

process.stdin.setEncoding("utf8");

process.stdin.on("data", async (chunk) => {
  buffer += chunk;
  const lines = buffer.split("\n");
  buffer = lines.pop(); // keep incomplete last line

  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) continue;

    let message;
    try {
      message = JSON.parse(trimmed);
    } catch {
      continue; // skip non-JSON lines
    }

    try {
      const response = await forwardToGrapuco(message);
      process.stdout.write(JSON.stringify(response) + "\n");
    } catch (err) {
      const errorResponse = {
        jsonrpc: "2.0",
        id:      message.id ?? null,
        error:   { code: -32603, message: err.message },
      };
      process.stdout.write(JSON.stringify(errorResponse) + "\n");
    }
  }
});

process.stdin.on("end", () => process.exit(0));

process.on("uncaughtException", (err) => {
  const msg = { jsonrpc: "2.0", id: null, error: { code: -32603, message: err.message } };
  process.stdout.write(JSON.stringify(msg) + "\n");
});
