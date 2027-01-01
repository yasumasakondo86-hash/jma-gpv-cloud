/**
 * 東京リージョン (hnd1: 羽田 / kix1: 大阪) 固定 RISH ストリーミング中継 Edge Function
 *
 * 京都大学 RISH サーバーが海外 IP (米国 GitHub Actions 等) を遮断している場合のみ、
 * Vercel 無料 Hobby プラン (クレカ不要) にこのリポジトリを1クリック連携することで
 * 日本国内 IP から GRIB2 / HTML をメモリバッファ無しで高速ストリーミング中継します。
 */

export const config = {
  runtime: "edge",
  regions: ["hnd1", "kix1"],
};

const ALLOWED_PREFIX = "/arch/jmadata/";
const UPSTREAM_ORIGIN = "http://database.rish.kyoto-u.ac.jp";

export default async function handler(request) {
  if (request.method !== "GET" && request.method !== "HEAD") {
    return new Response("Method Not Allowed", { status: 405 });
  }

  // 任意のトークン保護 (Vercel 環境変数 RELAY_TOKEN 設定時のみ検証)
  const expectedToken =
    typeof process !== "undefined" && process.env ? process.env.RELAY_TOKEN : "";
  if (expectedToken) {
    const gotToken = request.headers.get("x-relay-token") || "";
    if (gotToken !== expectedToken) {
      return new Response("Unauthorized", { status: 401 });
    }
  }

  const reqUrl = new URL(request.url);
  const targetPath = reqUrl.searchParams.get("path") || "";

  if (!targetPath.startsWith(ALLOWED_PREFIX) || targetPath.includes("..")) {
    return new Response(
      JSON.stringify({
        ok: true,
        service: "JMA-GPV Tokyo RISH Relay (hnd1/kix1)",
        usage: "/api/rish?path=/arch/jmadata/data/gpv/original/",
      }),
      { status: 200, headers: { "content-type": "application/json; charset=utf-8" } }
    );
  }

  const upstreamUrl = `${UPSTREAM_ORIGIN}${targetPath}`;
  const upstreamResp = await fetch(upstreamUrl, {
    method: request.method,
    headers: {
      "User-Agent":
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    },
  });

  const outHeaders = new Headers();
  for (const key of ["content-type", "content-length", "last-modified", "etag"]) {
    const val = upstreamResp.headers.get(key);
    if (val) outHeaders.set(key, val);
  }
  outHeaders.set("cache-control", "public, max-age=120");

  return new Response(upstreamResp.body, {
    status: upstreamResp.status,
    headers: outHeaders,
  });
}
