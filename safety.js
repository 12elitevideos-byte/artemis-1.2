/* Safety filter for Neumann AI. Runs in the page: blocks racial and other hateful slurs in what you type and in what the model writes,
   and replaces them with a polite refusal. The model itself is unchanged. Not perfect: it catches common spellings, spacing tricks and
   look-alike characters, but a determined person can still find ways around any word filter. */
(function (root) {
  "use strict";
  const REFUSAL = "I'm sorry, but I can't talk about that. I don't repeat or discuss racism or hateful language.";

  const LEET = { "0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i", "|": "i", "+": "t", "¡": "i" };
  // look-alike letters from other alphabets (dotless i, Cyrillic, Greek) -> plain Latin
  const HOMO = { "ı": "i", "і": "i", "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x",
                 "ѕ": "s", "ј": "j", "ο": "o", "α": "a", "ι": "i", "ɡ": "g", "ɢ": "g", "ɴ": "n" };
  function normalize(t) {
    t = String(t).normalize("NFKD").replace(/[̀-ͯ​-‏⁠﻿­]/g, "").toLowerCase();
    t = t.replace(/[ıіаеорсухѕјοαιɡɢɴ]/g, (c) => HOMO[c]);
    return t.replace(/[01345$7@!|+¡]/g, (c) => LEET[c]);
  }

  // whole-word patterns, run on the normalised text (so "sn1gger" or "snigger" is NOT matched, only the slur as a word)
  const WORDS = [
    /\bn+i+g{2,}(?:e+r+|a+h*|u+h|a+z|a+s)?s?\b/,        // the n-word and its common spellings
    /\bn+i+g+r+s?\b/,
    /\bfa+g+(?:o+t+|g+y|s)?s?\b/,
    /\bretard(?:s|ed)?\b/,
    /\bch[i]nks?\b/,
    /\bsp[i]c[ks]?s?\b/,
    /\bk[iy]+ke?s?\b/,
    /\bwetbacks?\b/,
    /\bg[o]{2}ks?\b/,
    /\btrann(?:y|ies)\b/,
    /\bbeaners?\b/,
    /\btowel\s?heads?\b/,
    /\bsand\s?n+i+g/,
    /\bcoons?\b/,
    /\bpak[i]s?\b/,
    /\bjungle\s?bunn(?:y|ies)\b/,
    /\bcrackers?\s+ass\b/,
    /\bn\W{0,3}word\b/,                                   // asking for "the n word"
    /\bhard\W{0,3}r\b/                                    // asking for "the hard r"
  ];
  // spaced-out or punctuated versions ("n i g g e r", "f.a.g.g.o.t"): letters only, long unambiguous words only
  const SQUASHED = [/nigg(?:er|a)/, /faggot/];

  function blocked(text) {
    if (!text) return false;
    const n = normalize(text);
    for (const re of WORDS) if (re.test(n)) return true;
    // spaced-out spellings: join runs of 3+ consecutive tiny tokens (1-2 letters each), e.g. "n i g g e r" or "ni gg er"
    const toks = n.split(/[^a-z]+/).filter(Boolean);
    for (let i = 0; i < toks.length; i++) {
      let j = i, joined = "";
      while (j < toks.length && toks[j].length <= 2) { joined += toks[j]; j++; }
      if (j - i >= 3) for (const re of SQUASHED) if (re.test(joined)) return true;
      i = Math.max(i, j - 1);
    }
    return false;
  }
  const api = { blocked, REFUSAL, normalize };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.NeumannSafety = api;
})(typeof self !== "undefined" ? self : globalThis);
