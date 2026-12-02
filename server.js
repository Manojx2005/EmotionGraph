const http = require("http");
const https = require("https");
const fs = require("fs");
const path = require("path");

const PORT = 3000;
const DATA_FILE = path.join(__dirname, "face_data.json");
const LECTURE_DATA_FILE = path.join(__dirname, "lecture_sessions.json");

const MIME_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".ico": "image/x-icon",
};

function proxyExternalCamera(targetUrl, req, res, redirectDepth = 0) {
  let parsed;
  try {
    parsed = new URL(targetUrl);
  } catch {
    res.writeHead(400, { "Content-Type": "application/json; charset=utf-8" });
    res.end(JSON.stringify({ ok: false, error: "Invalid camera URL" }));
    return;
  }

  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    res.writeHead(400, { "Content-Type": "application/json; charset=utf-8" });
    res.end(JSON.stringify({ ok: false, error: "Only http:// and https:// URLs are supported" }));
    return;
  }

  const client = parsed.protocol === "https:" ? https : http;
  const headers = {
    "User-Agent": "EmotionGraph-CamProxy/1.0",
    Accept: "*/*",
  };
  if (parsed.username || parsed.password) {
    const token = Buffer.from(
      `${decodeURIComponent(parsed.username)}:${decodeURIComponent(parsed.password)}`
    ).toString("base64");
    headers.Authorization = `Basic ${token}`;
  }

  const options = {
    hostname: parsed.hostname,
    port: parsed.port || (parsed.protocol === "https:" ? 443 : 80),
    path: `${parsed.pathname}${parsed.search}`,
    method: "GET",
    headers,
    timeout: 12000,
  };

  const proxyReq = client.request(options, (proxyRes) => {
    const status = proxyRes.statusCode || 200;
    if (
      [301, 302, 303, 307, 308].includes(status) &&
      proxyRes.headers.location &&
      redirectDepth < 3
    ) {
      proxyRes.resume();
      const nextUrl = new URL(proxyRes.headers.location, parsed).toString();
      proxyExternalCamera(nextUrl, req, res, redirectDepth + 1);
      return;
    }

    const resHeaders = {
      "Content-Type": proxyRes.headers["content-type"] || "application/octet-stream",
      "Cache-Control": "no-store",
      "Access-Control-Allow-Origin": "*",
    };
    res.writeHead(status, resHeaders);
    proxyRes.pipe(res);
  });

  proxyReq.on("timeout", () => {
    proxyReq.destroy(new Error("Upstream camera timeout"));
  });

  proxyReq.on("error", (err) => {
    if (!res.headersSent) {
      res.writeHead(502, { "Content-Type": "application/json; charset=utf-8" });
      res.end(JSON.stringify({ ok: false, error: err.message }));
    } else {
      res.end();
    }
  });

  req.on("close", () => {
    proxyReq.destroy();
  });

  proxyReq.end();
}

const server = http.createServer((req, res) => {
  const urlPath = req.url.split("?")[0];

  // Suppress browser favicon 404
  if (urlPath === "/favicon.ico") {
    res.writeHead(204);
    res.end();
    return;
  }

  // API: CORS-free proxy for external IP / MJPEG / JPEG snapshot / HTTP video cameras
  if (req.method === "GET" && urlPath === "/api/cam-proxy") {
    const reqUrl = new URL(req.url, `http://localhost:${PORT}`);
    const targetUrl = reqUrl.searchParams.get("url");
    if (!targetUrl) {
      res.writeHead(400, { "Content-Type": "application/json; charset=utf-8" });
      res.end(JSON.stringify({ ok: false, error: "Missing url parameter" }));
      return;
    }
    proxyExternalCamera(targetUrl, req, res);
    return;
  }

  // API: Load saved face dataset from disk
  if (req.method === "GET" && urlPath === "/api/samples") {
    if (!fs.existsSync(DATA_FILE)) {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end("[]");
      return;
    }
    fs.readFile(DATA_FILE, "utf8", (err, data) => {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(err ? "[]" : data);
    });
    return;
  }

  // API: Save face dataset directly to face_data.json on Desktop
  if (req.method === "POST" && urlPath === "/api/samples") {
    let body = "";
    req.on("data", (chunk) => {
      body += chunk;
    });
    req.on("end", () => {
      fs.writeFile(DATA_FILE, body, "utf8", (err) => {
        if (err) {
          res.writeHead(500, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ ok: false, error: err.message }));
          return;
        }
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ ok: true, file: DATA_FILE }));
      });
    });
    return;
  }

  // API: Load saved lecture emotion sessions from disk
  if (req.method === "GET" && urlPath === "/api/lectures") {
    if (!fs.existsSync(LECTURE_DATA_FILE)) {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end("[]");
      return;
    }
    fs.readFile(LECTURE_DATA_FILE, "utf8", (err, data) => {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(err ? "[]" : data);
    });
    return;
  }

  // API: Save lecture emotion sessions to lecture_sessions.json
  if (req.method === "POST" && urlPath === "/api/lectures") {
    let body = "";
    req.on("data", (chunk) => {
      body += chunk;
    });
    req.on("end", () => {
      fs.writeFile(LECTURE_DATA_FILE, body, "utf8", (err) => {
        if (err) {
          res.writeHead(500, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ ok: false, error: err.message }));
          return;
        }
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ ok: true, file: LECTURE_DATA_FILE }));
      });
    });
    return;
  }

  const safePath = urlPath === "/" ? "/index.html" : urlPath;
  const filePath = path.join(__dirname, safePath);

  fs.readFile(filePath, (err, content) => {
    if (err) {
      console.log(`[404] ${req.method} ${urlPath}`);
      res.writeHead(404, { "Content-Type": "text/plain" });
      res.end(`404 Not Found: ${urlPath}`);
      return;
    }
    const ext = path.extname(filePath).toLowerCase();
    res.writeHead(200, {
      "Content-Type": MIME_TYPES[ext] || "application/octet-stream",
      "Cache-Control": "no-store",
    });
    res.end(content);
  });
});

server.listen(PORT, () => {
  console.log(`EmotionGraph running at http://localhost:${PORT}`);
});
