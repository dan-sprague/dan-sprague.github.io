-- Sets the "Fig. 1." or "Table 1." that opens a numbered caption in bold.
-- Runs after Quarto has written the numbers in.

local function label(block)
  local inlines, text = block.content, ""
  for i = 1, math.min(#inlines, 8) do
    text = text .. pandoc.utils.stringify(inlines[i])
    if text:match("^%u%a+%.?\u{a0}%d+[%.:]%s*$") then
      local head, rest = pandoc.List(), pandoc.List()
      for j, x in ipairs(inlines) do (j <= i and head or rest):insert(x) end
      block.content = pandoc.List({ pandoc.Strong(head) }) .. rest
      return block
    end
  end
end

return { { Plain = label } }
