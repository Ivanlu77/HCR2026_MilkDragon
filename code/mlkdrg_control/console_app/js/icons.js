// The page's few icons: 20 px line drawings, coloured by the text.
const svg = body => `<svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${body}</svg>`;
export const ICONS = {
  data: svg('<ellipse cx="12" cy="6" rx="7" ry="2.800"/><path d="M5 6v6c0 1.500 3.100 2.800 7 2.800s7-1.300 7-2.800V6M5 12v6c0 1.500 3.100 2.800 7 2.800s7-1.300 7-2.800v-6"/>'),
  run: svg('<circle cx="12" cy="12" r="9"/><path d="M10 8.5v7l6-3.500z"/>'),
  tasks: svg('<path d="M9 6h11M9 12h11M9 18h11"/><circle cx="4.500" cy="6" r="1.300"/><circle cx="4.500" cy="12" r="1.300"/><circle cx="4.500" cy="18" r="1.300"/>'),
  map: svg('<path d="M9 4 3.500 6.500v13.500L9 17.500l6 2.500 5.500-2.500V4L15 6.500z"/><path d="M9 4v13.500M15 6.500V20"/>'),
  manual: svg('<rect x="3" y="7" width="18" height="11" rx="3"/><path d="M8 11v3M6.500 12.500h3"/><circle cx="15.500" cy="11.500" r=".8"/><circle cx="17.500" cy="13.800" r=".8"/>'),
  policy: svg('<rect x="5" y="8" width="14" height="10" rx="2.500"/><path d="M12 8V5M9.500 4.500h5M3 12v3M21 12v3"/><circle cx="9.500" cy="13" r="1"/><circle cx="14.500" cy="13" r="1"/>'),
  jetson: svg('<rect x="6" y="6" width="12" height="12" rx="2"/><rect x="9.500" y="9.500" width="5" height="5" rx="1"/><path d="M9 3v3M12 3v3M15 3v3M9 18v3M12 18v3M15 18v3M3 9h3M3 12h3M3 15h3M18 9h3M18 12h3M18 15h3"/>'),
  debug: svg('<rect x="7" y="8" width="10" height="12" rx="5"/><path d="M9.500 8a2.500 2.500 0 0 1 5 0M12 12v8M3 13h4M17 13h4M4 8.500l3 2M20 8.500l-3 2M4 19l3-2M20 19l-3-2"/>'),
  system: svg('<path d="M4 7h9M17 7h3M4 12h3M11 12h9M4 17h11M19 17h1"/><circle cx="15" cy="7" r="2"/><circle cx="9" cy="12" r="2"/><circle cx="17" cy="17" r="2"/>'),
  check: svg('<path d="m5 12.500 4.500 4.500L19 7.500"/>'),
  camera: svg('<path d="M4 8h3l1.500-2h7L17 8h3v11H4z"/><circle cx="12" cy="13" r="3.200"/>'),
};
