-- Runs on every page. Reads `readership` in _quarto.yml and adds:
--   * a <link> for each feed, so that feed readers can find them
--   * on pages with `subscribe: true`, the SendRSS form and the feed links.
--     Without a SendRSS widget id only the feed links are shown.
-- Styled in styles.scss.

local str = pandoc.utils.stringify

local function esc(s)
  return (s:gsub("&", "&amp;"):gsub("<", "&lt;"):gsub(">", "&gt;"):gsub('"', "&quot;"))
end

function Pandoc(doc)
  local config = doc.meta.readership
  if not config or not quarto.doc.is_format("html") then return nil end

  -- Quarto itself adds the <link> for the feed that a page generates.
  local own = doc.meta.listing and doc.meta.listing.feed
    and "/" .. pandoc.path.split_extension(pandoc.path.filename(quarto.doc.input_file)) .. ".xml"

  local head, links = {}, {}
  for _, feed in ipairs(config.feeds) do
    local label, title, href = esc(str(feed.label)), esc(str(feed.title)), esc(str(feed.href))
    if not (own and href:sub(-#own) == own) then
      table.insert(head, ('<link rel="alternate" type="application/rss+xml" title="%s" href="%s">'):format(title, href))
    end
    table.insert(links, ('<a class="no-external" href="%s">%s</a>'):format(href, label))
  end
  quarto.doc.include_text("in-header", table.concat(head, "\n"))

  if not doc.meta.subscribe then return nil end
  local widget = config.sendrss and str(config.sendrss) or ""
  -- The script puts the form where the script tag is.
  local form = widget == "" and "" or
    ('<script src="https://sendrss.com/api/v1/widget.js" data-widget="%s" async></script>\n'):format(esc(widget))
  -- The form is in a shadow root, so Quarto cannot tell that a text box has the
  -- focus, and typing "s", "f" or "/" there would open the site search. Keep
  -- the form's key presses from reaching Quarto's shortcut handler.
  doc.blocks:insert(pandoc.RawBlock("html", '<div class="subscribe" onkeyup="event.stopPropagation()">\n' .. form
    .. '<p>rss: ' .. table.concat(links, ", ") .. "</p>\n</div>"))
  return doc
end
