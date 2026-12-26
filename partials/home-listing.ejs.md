<%
// Homepage listing: articles grouped by year, newest first. Each entry is a
// date, a linked title and one line of description.
//
// Dates arrive already formatted by `date-format` in index.qmd ("2025 Apr 02"),
// so the year is the first word and the rest is what is shown.
//
// The line of description is the first sentence of the post's `description`.
// The whole of it appears on the post itself and in the RSS feed.
const firstSentence = (text) => (text.match(/^.*?[.?!](?=\s|$)/s) || [text])[0];

const years = [];
for (const item of items) {
  const [year, ...day] = String(item.date).split(" ");
  if (!years.length || years[years.length - 1].year !== year) years.push({ year, posts: [] });
  years[years.length - 1].posts.push({ item, day: day.join(" ") });
}
%>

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
</div>
</li>
<% } %>
</ul>
```

<% } %>
