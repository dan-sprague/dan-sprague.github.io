-- Adds to every post, from its front matter:
--   * BlogPosting structured data and og:type
--   * a line naming its series, linking the series' page if it has one and the
--     other parts once there are any
--   * a suggested citation with a BibTeX download and a copy-link button
--   * links to the previous and next part of its series, or to the previous
--     and next post if it has no other parts
-- and, where the post uses them:
--   * `::: {.derivation}` becomes a block that opens on click. Its label is
--     "Derivation" unless the div has a `summary` attribute.
--   * a numbered figure written as ![caption](file){#fig-name} gets a
--     download link at the end of its caption.
-- Styled in article.scss.

local str = pandoc.utils.stringify
local path = pandoc.path

local function read_file(name)
  local f = io.open(name, "r")
  if not f then return nil end
  local text = f:read("a")
  f:close()
  return text
end

local function esc(s)
  return (s:gsub("&", "&amp;"):gsub("<", "&lt;"):gsub(">", "&gt;"):gsub('"', "&quot;"))
end

local function front_matter(name)
  local text = read_file(name)
  local yaml = text and text:match("^%-%-%-\r?\n(.-)\r?\n%-%-%-")
  return yaml and pandoc.read("---\n" .. yaml .. "\n---\n", "markdown").meta
end

local function html(s) return pandoc.RawBlock("html", s) end

local root = quarto.project.directory or path.join({path.directory(quarto.doc.input_file), "..", ".."})
local site = pandoc.read("---\n" .. read_file(path.join({root, "_quarto.yml"})) .. "\n---\n", "markdown").meta
local site_url = str(site.website["site-url"]):gsub("/$", "")
local site_name = str(site.website.title)
local author = str(site.author)

-- Published posts, oldest first.
local function published(current)
  local posts = {}
  for _, slug in ipairs(pandoc.system.list_directory(path.join({root, "posts"}))) do
    local meta = front_matter(path.join({root, "posts", slug, "index.qmd"}))
    if meta and meta.title and meta.date and (slug == current or not meta.draft) then
      table.insert(posts, {
        slug = slug, meta = meta, title = str(meta.title), date = str(meta.date),
        series = meta.series and str(meta.series),
      })
    end
  end
  table.sort(posts, function(a, b)
    if a.date == b.date then return a.slug < b.slug end
    return a.date < b.date
  end)
  return posts
end

local function link(post, rel)
  return ('<a class="no-external"%s href="../%s/index.html">%s</a>'):format(
    rel and (' rel="' .. rel .. '"') or "", post.slug, esc(post.title))
end

local function structured_data(post, url)
  local m = post.meta
  local data = {
    ["@context"] = "https://schema.org", ["@type"] = "BlogPosting",
    headline = post.title, datePublished = post.date, url = url,
    mainEntityOfPage = url,
    author = { ["@type"] = "Person", name = author, url = site_url .. "/about.html" },
    isPartOf = { ["@type"] = "Blog", name = site_name, url = site_url .. "/" },
  }
  if m.description then data.description = str(m["description-meta"] or m.description) end
  if m["date-modified"] then data.dateModified = str(m["date-modified"]) end
  local card = type(m["open-graph"]) == "table" and m["open-graph"].image
  local image = card or m.image
  if image then
    data.image = site_url .. "/" .. path.normalize(path.join({"posts", post.slug, str(image)}))
    -- Resolve ../ so that shared images have a plain address.
    while data.image:find("/[^/]+/%.%./") do data.image = data.image:gsub("/[^/]+/%.%./", "/", 1) end
  end
  if m.keywords then
    local words = {}
    for _, k in ipairs(m.keywords) do table.insert(words, str(k)) end
    data.keywords = words
  end
  local json = pandoc.json.encode(data):gsub("</", "<\\/")
  return '<meta property="og:type" content="article">\n<script type="application/ld+json">' .. json .. "</script>"
end

-- The series' name, linked to series/<name-in-lower-case-with-hyphens>.qmd if it exists.
local function series_name(name)
  local slug = name:lower():gsub("[^a-z0-9]+", "-"):gsub("^%-", ""):gsub("%-$", "")
  if not read_file(path.join({root, "series", slug .. ".qmd"})) then return esc(name) end
  return ('<a class="no-external" href="../../series/%s.html">%s</a>'):format(slug, esc(name))
end

local function series_line(post, posts)
  if not post.series then return nil end
  local parts, at = {}, 0
  for _, p in ipairs(posts) do
    if p.series == post.series then
      table.insert(parts, p)
      if p.slug == post.slug then at = #parts end
    end
  end
  if #parts < 2 then
    return html(('<p class="post-series">Series: %s</p>'):format(series_name(post.series)))
  end
  local rows = {}
  for _, p in ipairs(parts) do
    table.insert(rows, p.slug == post.slug
      and ('<li aria-current="true">%s</li>'):format(esc(p.title))
      or ("<li>%s</li>"):format(link(p)))
  end
  return html(('<details class="post-series"><summary>Series: %s, part %d of %d</summary><ol>%s</ol></details>')
    :format(series_name(post.series), at, #parts, table.concat(rows)))
end

local function citation(post, url)
  local year, month, day = post.date:match("^(%d+)-(%d+)-(%d+)")
  local given, family = author:match("^(.-)%s+(%S+)$")
  local key = family:lower() .. year .. post.slug:gsub("^[%d%-]+", ""):match("^[^%-]+")
  local bib = ("@online{%s,\n  author = {%s, %s},\n  title = {{%s}},\n  journal = {%s},\n  date = {%s-%s-%s},\n  year = {%s},\n  url = {%s},\n  langid = {en}\n}\n")
    :format(key, family, given, post.title:gsub("([&%%#_])", "\\%1"), site_name, year, month, day, year, url)
  local data = bib:gsub("[^A-Za-z0-9%-%._~]", function(c)
    return (c:gsub(".", function(b) return ("%%%02X"):format(b:byte()) end))
  end)
  return {
    pandoc.Header(2, "Citation", pandoc.Attr("citation", {"appendix"})),
    html(('<p>%s, %s. (%s). %s. <em>%s</em>. <a class="no-external" href="%s">%s</a></p>\n'
      .. '<p class="citation-links"><a class="no-external" download="%s.bib" href="data:application/x-bibtex;charset=utf-8,%s">Download BibTeX</a> '
      .. '<button type="button" onclick="navigator.clipboard.writeText(\'%s\').then(() => { this.textContent = \'Link copied\'; })">Copy link</button></p>')
      :format(esc(family), given:sub(1, 1), year, esc(post.title), esc(site_name), url, url, key, data, url)),
  }
end

local function neighbours(post, posts)
  local parts = {}
  for _, p in ipairs(posts) do
    if post.series and p.series == post.series then table.insert(parts, p) end
  end
  local unit = ""
  if #parts > 1 then posts, unit = parts, " part" end
  local at
  for i, p in ipairs(posts) do if p.slug == post.slug then at = i end end
  local before, after = posts[at - 1], posts[at + 1]
  if not (before or after) then return nil end
  local out = {}
  if before then table.insert(out, '<p><span>Previous' .. unit .. '</span> ' .. link(before, "prev") .. "</p>") end
  if after then table.insert(out, '<p><span>Next' .. unit .. '</span> ' .. link(after, "next") .. "</p>") end
  return html('<nav class="post-nav" aria-label="Previous and next">' .. table.concat(out) .. "</nav>")
end

local function derivation(div)
  if not div.classes:includes("derivation") then return nil end
  local out = pandoc.List({ html(('<details class="derivation"><summary>%s</summary>')
    :format(esc(div.attributes.summary or "Derivation"))) })
  out:extend(div.content)
  out:insert(html("</details>"))
  return out
end

local function figure_download(fig)
  if not fig.identifier:match("^fig%-") then return nil end
  local src
  fig:walk({ Image = function(img) src = src or img.src end })
  local last = fig.caption.long[#fig.caption.long]
  if not src or src:match("^%a+:") or not last then return nil end
  local kind = (src:match("%.(%w+)$") or "file"):upper()
  last.content:extend({ pandoc.Space(), pandoc.Link("Download " .. kind, src, "",
    pandoc.Attr("", {"figure-download", "no-external"}, { download = path.filename(src) })) })
  return fig
end

function Pandoc(doc)
  if not quarto.doc.is_format("html") then return nil end
  doc = doc:walk({ Div = derivation, Figure = figure_download })

  local slug = path.filename(path.directory(quarto.doc.input_file))
  local posts, post = published(slug), nil
  for _, p in ipairs(posts) do if p.slug == slug then post = p end end
  if not post then return doc end

  local url = site_url .. "/posts/" .. slug .. "/"
  quarto.doc.include_text("in-header", structured_data(post, url))
  local series = series_line(post, posts)
  if series then doc.blocks:insert(1, series) end
  local nav = neighbours(post, posts)
  if nav then doc.blocks:insert(nav) end
  doc.blocks:extend(citation(post, url))
  return doc
end
