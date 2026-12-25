import type { APIRoute } from "astro";
import { thumbs } from "../_catalog";

export function getStaticPaths() {
  return Object.entries(thumbs).map(([name, { svg }]) => ({ params: { name }, props: { svg } }));
}

export const GET: APIRoute = ({ props }) =>
  new Response(
    `<svg xmlns="http://www.w3.org/2000/svg" width="480" height="360" viewBox="0 0 120 90" fill="none">${props.svg}</svg>\n`,
    { headers: { "Content-Type": "image/svg+xml" } },
  );
