import { defineConfig } from "astro/config";

// Read the Docs serves the site below a path such as /en/latest/.
// Without these variables the site builds at the root, as before.
export default defineConfig({
  site: process.env.ASTRO_SITE?.trim() || undefined,
  base: process.env.ASTRO_BASE?.trim() || "/",
});
