# Unreleased Changes

## Breaking & Behavior Changes

- **skilltoolset:** The XML skills catalog in `tool/skilltoolset` now escapes `'` as `&#x27;` and `"` as `&quot;`, while keeping literal `&#39;` and `&#34;` text escaped as `&amp;#39;` and `&amp;#34;`. Previously, single and double quotes were escaped as `&#39;` and `&#34;`.
