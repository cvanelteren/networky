export type SectionTone = "start" | "guide" | "advanced" | "ref";

export interface NavItem {
  label: string;
  href: string;
}

export interface SidebarSection {
  title: string;
  tone: SectionTone;
  items: NavItem[];
}

export const GUIDE_NAV: NavItem[] = [
  { label: "Layouts", href: "/layouts" },
  { label: "Centrality", href: "/centrality" },
  { label: "Cookbook", href: "/cookbook" },
  { label: "Insights", href: "/insights" },
  { label: "How about", href: "/how-about" },
];

export const TOP_NAV: NavItem[] = [
  { label: "Get started", href: "/getting-started" },
  { label: "Migration", href: "/migration" },
  { label: "API", href: "/api" },
  { label: "Benchmarks", href: "/benchmarks" },
  { label: "Architecture", href: "/architecture" },
];

export function isGuidePath(currentPath: string): boolean {
  const clean =
    currentPath.length > 1 && currentPath.endsWith("/")
      ? currentPath.slice(0, -1)
      : currentPath;
  return GUIDE_NAV.some(
    (item) => clean === item.href || clean.startsWith(`${item.href}/`),
  );
}

export const SIDEBAR_SECTIONS: SidebarSection[] = [
  {
    title: "Start",
    tone: "start",
    items: [
      { label: "Overview", href: "/" },
      { label: "Getting started", href: "/getting-started" },
    ],
  },
  {
    title: "Guide",
    tone: "guide",
    items: [
      { label: "Layouts", href: "/layouts" },
      { label: "Centrality", href: "/centrality" },
      { label: "Cookbook", href: "/cookbook" },
      { label: "Insights", href: "/insights" },
      { label: "Migration", href: "/migration" },
      { label: "How about", href: "/how-about" },
    ],
  },
  {
    title: "Performance",
    tone: "advanced",
    items: [
      { label: "Benchmarks", href: "/benchmarks" },
    ],
  },
  {
    title: "Reference",
    tone: "ref",
    items: [
      { label: "API reference", href: "/api" },
      { label: "Architecture", href: "/architecture" },
      { label: "AI policy", href: "/ai-policy" },
    ],
  },
];

export const PAGE_ORDER: NavItem[] = [
  { label: "Getting started", href: "/getting-started" },
  { label: "Layouts", href: "/layouts" },
  { label: "Centrality", href: "/centrality" },
  { label: "Cookbook", href: "/cookbook" },
  { label: "Insights", href: "/insights" },
  { label: "Migration", href: "/migration" },
  { label: "How about", href: "/how-about" },
  { label: "API reference", href: "/api" },
  { label: "Benchmarks", href: "/benchmarks" },
  { label: "Architecture", href: "/architecture" },
  { label: "AI policy", href: "/ai-policy" },
];

export function getSectionTone(currentPath: string): SectionTone {
  if (isGuidePath(currentPath) || currentPath.startsWith("/migration")) return "guide";
  if (currentPath.startsWith("/benchmarks")) return "advanced";
  if (["/architecture", "/api", "/ai-policy"].some((path) => currentPath.startsWith(path))) {
    return "ref";
  }
  return "start";
}

export function getPrevNext(currentPath: string): { prev?: NavItem; next?: NavItem } {
  const idx = PAGE_ORDER.findIndex((item) => item.href === currentPath);
  if (idx === -1) return {};
  return {
    prev: idx > 0 ? PAGE_ORDER[idx - 1] : undefined,
    next: idx < PAGE_ORDER.length - 1 ? PAGE_ORDER[idx + 1] : undefined,
  };
}
