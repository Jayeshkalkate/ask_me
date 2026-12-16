# UI redesign notes

**Concept: "stamp-pad ink."** Documents are authenticated with ink stamps, so the
interface uses stamp indigo as its primary colour, marigold as the single warm accent,
and indigo-tinted neutrals instead of flat grey.

| Token | Light | Dark |
|---|---|---|
| Ink (primary) | `#4F5BD5` / hover `#3E49BA` | `#7F89FF` for text, `#4F5BD5` for buttons |
| Marigold (accent) | `#F2A900` | `#F2A900` |
| Paper / Night | `#F5F6FB` | `#0B0D1C` |
| Text | `#1A1D3A` | `#E3E5F6` |

**Type:** Newsreader (headings) + Public Sans (UI and body).

**Where things live**
- `static/css/askme-ui.css` – all new design tokens, hover/press states, motion, footer, hero, stamp, loader.
- `templates/base.html` – new header wordmark, fonts, footer, Tailwind palette override (gray/slate/indigo/blue now use the ink-tinted scale).
- `templates/index.html` – chat header, welcome state, quick-reply chips, input copy.
- All other templates – palette remapped; heroes use `.page-hero`; emoji icons replaced by `.icon-tile`.

**Motion:** one page-load reveal, a stamp-press loader and welcome stamp, and hover/press feedback
on buttons, chips, cards and nav. All of it is switched off under `prefers-reduced-motion`.

Service-worker cache bumped to `ask-me-v5` so installed PWAs pick up the new stylesheet.

## December 2026 navigation, footer and chat layout update

- Public information navigation is now in the global header: About & Services, Contact, Privacy & data controls, and Terms & conditions.
- The former Services content is consolidated into the About page under `#services`; the legacy `/services/` route redirects to that section.
- About, Contact, Privacy and Terms pages share a related-page navigation section so visitors can move between them without returning to the footer.
- The global footer contains only a centred copyright line and the requested developer credit. The DEVJAYESH name links to `https://devjayesh-portfolio.netlify.app/`.
- The chatbot is an edge-to-edge workspace below the site header. The minimise button, floating reopen launcher and their JavaScript/CSS behaviour have been removed. On the chat page, the mobile bottom navigation is hidden so it cannot overlap the composer.

