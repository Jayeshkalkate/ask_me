# UI design notes

**Concept: "aubergine & clay."** ASK_ME uses aubergine plum as its primary interface colour, a warm clay accent, and ivory-paper neutrals. The previous indigo/blue-heavy palette has been replaced across the templates and shared UI stylesheet.

| Token | Light | Dark |
|---|---|---|
| Aubergine (primary) | `#684B68` / hover `#503A52` | `#CEB6D1` for links and focus, `#684B68` for primary actions |
| Clay (accent) | `#D28A5C` | `#D28A5C` |
| Paper / Night | `#FBF8F2` | `#111A15` |
| Text | `#28332D` | `#EBEEE8` |

**Type:** Newsreader (headings) + Public Sans (UI and body).

**Where things live**
- `static/css/askme-ui.css` – design tokens, hover/press states, motion, responsive footer, hero, stamp and loader.
- `templates/base.html` – header, responsive footer, fonts, theme variables and Tailwind plum utility palette.
- `templates/index.html` – chat header, welcome state, quick-reply chips and input copy.
- Other templates – shared colour palette, `.page-hero`, and `.icon-tile` styling.

**Motion:** page-load reveal, stamp-press loader and hover/press feedback on buttons, chips, cards and navigation. Motion is reduced under `prefers-reduced-motion`.

## December 2026 navigation and footer

- Public information navigation is in the global header: About & Services, Contact, Privacy & data controls, and Terms & conditions.
- The former Services content is consolidated into About under `#services`; the legacy `/services/` route redirects to that section.
- Repeated related-page panels have been removed from the informational pages.
- The footer contains only a centred copyright line and developer credit. DEVJAYESH links to `https://devjayesh-portfolio.netlify.app/`. The footer wraps and scales across mobile, tablet and desktop widths, supports safe-area insets, and provides hover/focus feedback for keyboard and pointer users.
- Public phone and support-email display cards have been removed from Contact, and the personal support email has been removed from the Privacy page. The visitor email field in the Contact form remains so the team can reply. Contact-form delivery uses the `CONTACT_RECIPIENT_EMAIL` environment variable instead of embedding a personal address in source code; configure it in the deployment environment.
- The chatbot is an edge-to-edge workspace below the site header. The minimise button, floating reopen launcher and their JavaScript/CSS behaviour have been removed. On the chat page, the mobile bottom navigation is hidden so it cannot overlap the composer.
