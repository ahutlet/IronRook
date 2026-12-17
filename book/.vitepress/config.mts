import { defineConfig } from "vitepress";

// IronRook's documentation, published at https://ironrook.dev/docs by the
// website's build (which sets DOCS_OUT to its own output folder).
export default defineConfig({
  title: "IronRook",
  titleTemplate: ":title · IronRook docs",
  description: "Documentation for IronRook, a UCI chess engine in Rust with an NNUE trained only on its own games.",
  lang: "en",
  srcDir: "src",
  base: "/docs/",
  outDir: process.env.DOCS_OUT || ".vitepress/dist",
  cleanUrls: true,
  lastUpdated: false,
  head: [
    ["link", { rel: "icon", type: "image/png", href: "/docs/images/logo.png" }],
    ["meta", { name: "theme-color", content: "#191d22" }],
  ],
  // Each page names its own address (the one in the sitemap) as the canonical one.
  transformPageData(pageData) {
    const path = pageData.relativePath.replace(/(^|\/)index\.md$/, "$1").replace(/\.md$/, "");
    pageData.frontmatter.head ??= [];
    pageData.frontmatter.head.push(["link", { rel: "canonical", href: `https://ironrook.dev/docs/${path}` }]);
  },
  themeConfig: {
    logo: "/images/logo.png",
    siteTitle: "IronRook Docs",
    nav: [
      { text: "Home", link: "https://ironrook.dev/", target: "_self", noIcon: true },
      { text: "Docs", link: "/", activeMatch: "^/" },
      { text: "Play", link: "https://ironrook.dev/play", target: "_self", noIcon: true },
      { text: "Games", link: "https://ironrook.dev/games", target: "_self", noIcon: true },
      { text: "Download", link: "https://ironrook.dev/download", target: "_self", noIcon: true },
    ],
    socialLinks: [{ icon: "github", link: "https://github.com/ahutlet/IronRook" }],
    sidebar: [
      { text: "IronRook", items: [{ text: "Introduction", link: "/" }] },
      {
        text: "Using IronRook",
        items: [
          { text: "Getting started", link: "/using/getting-started" },
          { text: "In a chess program", link: "/using/gui" },
          { text: "Options", link: "/using/options" },
          { text: "Opening book and tablebases", link: "/using/book-and-tablebases" },
          { text: "The command line", link: "/using/command-line" },
          { text: "Running a Lichess bot", link: "/using/lichess-bot" },
        ],
      },
      {
        text: "How it works",
        items: [
          { text: "Board and moves", link: "/inside/board" },
          { text: "Search", link: "/inside/search" },
          { text: "Time management", link: "/inside/time" },
          { text: "The network", link: "/inside/network" },
          { text: "How it learned", link: "/inside/learning" },
        ],
      },
      {
        text: "Training nets",
        items: [
          { text: "Data and training", link: "/TRAINING" },
          { text: "The self-play data", link: "/DATA" },
        ],
      },
      {
        text: "Development",
        items: [
          { text: "Building from source", link: "/development/building" },
          { text: "Testing changes", link: "/TESTING" },
          { text: "Contributing", link: "/CONTRIBUTING" },
        ],
      },
      {
        text: "Reference",
        items: [
          { text: "All UCI options", link: "/reference/all-options" },
          { text: "Net file format", link: "/reference/net-format" },
          { text: "Release history", link: "/reference/releases" },
          { text: "Credits and licence", link: "/reference/credits" },
        ],
      },
    ],
    outline: { level: [2, 3], label: "On this page" },
    search: { provider: "local" },
    editLink: {
      pattern: "https://github.com/ahutlet/IronRook/edit/main/book/src/:path",
      text: "Edit this page on GitHub",
    },
    docFooter: { prev: "Previous", next: "Next" },
    footer: {
      message: 'IronRook is free software under the <a href="https://github.com/ahutlet/IronRook/blob/main/LICENSE">AGPL-3.0</a>.',
      copyright: "© 2026 Alexander Hutlet",
    },
  },
});
