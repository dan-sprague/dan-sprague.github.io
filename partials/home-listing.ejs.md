<%
// The list of articles on the homepage and the writing page: grouped by year,
// newest first. Each entry is a date, a linked title and one line of description.
//
// With `template-params: preview: true` (writing.qmd) the newest article comes
// first on its own, with its whole description and its image.
//
// With `series: true` (writing.qmd only) a post whose front matter has
// `series: "Name"` gets a line that opens to show the other parts. Parts are
// numbered oldest first; a series of one shows nothing.
//
// Dates arrive already formatted by the page's `date-format` ("2025 Apr 02"),
// so the year is the first word and the rest is what is shown.
//
// The line of description is the first sentence of the post's `description`.
// The whole of it appears on the post itself and in the RSS feed.
const firstSentence = (text) => (text.match(/^.*?[.?!](?=\s|$)/s) || [text])[0];

const preview = typeof templateParams !== "undefined" && templateParams?.preview;
const latest = preview ? items[0] : undefined;

const showSeries = typeof templateParams !== "undefined" && templateParams?.series;
const partsOf = (item) =>
  showSeries && item.series ? items.filter((other) => other.series === item.series).reverse() : [];

const seriesLine = (item) => {
  const parts = partsOf(item);
  if (parts.length < 2) return "";
  const rows = parts.map((part) => part === item
    ? `<li aria-current="true">${part.title}</li>`
    : `<li><a class="no-external" href="${part.path}">${part.title}</a></li>`);
  return `<details class="series"><summary>${item.series}, part ${parts.indexOf(item) + 1} of ${parts.length}</summary><ol>${rows.join("")}</ol></details>`;
};

const years = [];
for (const item of latest ? items.slice(1) : items) {
  const [year, ...day] = String(item.date).split(" ");
  if (!years.length || years[years.length - 1].year !== year) years.push({ year, posts: [] });
  years[years.length - 1].posts.push({ item, day: day.join(" ") });
}
%>

<% if (latest) { %>

```{=html}
<article class="latest">
<p class="latest-date">Latest, <%= latest.date %></p>
<h2 class="no-anchor"><a class="no-external" href="<%- latest.path %>"><%= latest.title %></a></h2>
<% if (latest.description) { %><p><%= latest.description %></p><% } %>
<%= seriesLine(latest) %>
<% if (latest.image) { %><a class="latest-image no-external" href="<%- latest.path %>" tabindex="-1" aria-hidden="true"><img src="<%- latest.image %>" alt=""></a><% } %>
<p><a class="no-external" href="<%- latest.path %>">Read the article</a></p>
</article>
```

## More writing

<% } %>

<% for (const { year, posts } of years) { %>

```{=html}
<h3 class="year no-anchor"><%= year %></h3>
<ul class="articles">
<% for (const { item, day } of posts) { %>
<li>
<span class="article-date"><%= day %></span>
<div>
<a class="article-title no-external" href="<%- item.path %>"><%= item.title %></a>
<% if (item.description) { %><p class="article-description"><%= firstSentence(item.description) %></p><% } %>
<%= seriesLine(item) %>
</div>
</li>
<% } %>
</ul>
```

<% } %>
