<%
// Homepage listing. Same markup as Quarto's default listing (so the category
// filter and the existing card styles keep working), plus one addition: a
// post may list `featured-figures` in its front matter, and those are shown
// when the post is the featured (first) card. See "Homepage listing" in
// styles.css for the layout.
//
//   featured-figures:
//     - ../../assets/images/example/overview.png
//     - ../../assets/images/example/result.png
//
// Paths are written as they would be inside the post, relative to its folder.
//
// The small thumbnail comes from the post's `image`. A custom template does
// not get Quarto's automatic "first image in the post" fallback, so a post
// without `image` simply has no thumbnail.

// Resolve a post-relative path against the post's own URL.
const resolve = (item, src) => {
  if (/^([a-z]+:)?\/\//i.test(src) || src.startsWith("/")) return src;
  const parts = item.path.split("/").slice(0, -1);
  for (const part of src.split("/")) {
    if (part === "..") parts.pop();
    else if (part !== ".") parts.push(part);
  }
  return parts.join("/");
};

const figuresOf = (item) => {
  const listed = item["featured-figures"];
  if (!listed) return [];
  return (Array.isArray(listed) ? listed : [listed]).map((src) => resolve(item, String(src)));
};

const categoryId = (category) => btoa(encodeURIComponent(category));
%>

::: {.list .quarto-listing-default}

<% for (const item of items) { %>
<% const figures = figuresOf(item); %>

::: {.quarto-post .image-right <%= figures.length ? ".has-figures" : "" %> <%= metadataAttrs(item) %>}

```{=html}
<div class="thumbnail"><a href="<%- item.path %>" class="no-external">
<% if (item.image) { %>
<img loading="lazy" src="<%- item.image %>" class="thumbnail-image card-img" alt="<%- item['image-alt'] || '' %>">
<% } %>
</a></div>
```

::: {.body}

<h3 class="no-anchor listing-title"><a href="<%- item.path %>" class="no-external"><%= item.title %></a></h3>

<% if (item.categories) { %>

```{=html}
<div class="listing-categories">
<% for (const category of item.categories) { %>
<div class="listing-category" onclick="window.quartoListingCategory('<%= categoryId(category) %>'); return false;"><%= category %></div>
<% } %>
</div>
```

<% } %>

<% if (item.description) { %>

```{=html}
<div class="delink listing-description"><a href="<%- item.path %>" class="no-external">
```

<%= item.description %>

```{=html}
</a></div>
```

<% } %>

:::

::: {.metadata}

```{=html}
<a href="<%- item.path %>" class="no-external">
<% if (item.date) { %><div class="listing-date"><%= item.date %></div><% } %>
<% if (item.author) { %><div class="listing-author"><%= item.author %></div><% } %>
</a>
```

:::

<% if (figures.length) { %>

```{=html}
<div class="featured-figures">
<% for (const src of figures) { %>
<a href="<%- item.path %>" class="no-external featured-figure"><img loading="lazy" src="<%- src %>" alt=""></a>
<% } %>
</div>
```

<% } %>

:::

<% } %>

:::
