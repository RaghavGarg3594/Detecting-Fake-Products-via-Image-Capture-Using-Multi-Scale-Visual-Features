# Post-process the Word conversion of the final report:
#  - page break before every front-matter heading, chapter and the bibliography
#  - keep each figure with its caption
#  - rebuild Contents / List of Tables / List of Figures with page numbers taken from the Word layout
param([string]$Docx = (Join-Path $PSScriptRoot "..\FakeProductDetection_Sumit_Panel3.docx"))
$Docx = (Resolve-Path $Docx).Path

# headings in order (level, title), written by build_final.py from the PDF bookmarks; numbers are generated here
$tocJson = Get-Content -Raw -Encoding UTF8 (Join-Path $PSScriptRoot "build\toc.json") | ConvertFrom-Json
$toc = @(foreach ($e in $tocJson) { ,@([int]$e.l, [string]$e.t) })
if ($toc.Count -lt 10) { throw "toc.json not read correctly ($($toc.Count) entries)" }

function Roman([int]$n) { $m=@(10,'x'),@(9,'ix'),@(5,'v'),@(4,'iv'),@(1,'i'); $s=''; foreach($p in $m){ while($n -ge $p[0]){ $s+=$p[1]; $n-=$p[0] } }; $s }
function Norm([string]$t) { ($t -replace '[\r\a]','' -replace '\s+',' ').Trim() }

$w = New-Object -ComObject Word.Application; $w.Visible = $false; $w.DisplayAlerts = 0
try {
 $d = $w.Documents.Open($Docx, $false, $false)
 $ps = $d.Sections(1).PageSetup; $textW = $ps.PageWidth - $ps.LeftMargin - $ps.RightMargin

 # paragraph texts are read once per snapshot (indexing Paragraphs(i) is slow in large documents)
 function Snap { $script:P = [System.Collections.ArrayList]@($null); $script:T = [System.Collections.ArrayList]@($null)
   foreach ($q in $d.Paragraphs) { [void]$script:T.Add((Norm $q.Range.Text)) } }
 function FindPara([string]$re, [int]$from) { for ($i=[Math]::Max(1,$from); $i -lt $script:T.Count; $i++) { if ($script:T[$i] -match $re) { return $i } }; return -1 }
 function Para([int]$i) { $d.Paragraphs.Item($i) }
 function PageOf($r) { $n = $r.Information(1); if ($r.Sections(1).Index -eq 1) { Roman $n } else { "$n" } }

 # page breaks + keep figures with captions
 foreach ($p in $d.Paragraphs) {
  $tx = Norm $p.Range.Text
  if ($tx -match '^(Certificate|Declaration|Acknowledgement|Contents|List of Tables|List of Figures|List of Abbreviations|Abstract|Chapter \d|Bibliography)$') { $p.PageBreakBefore = -1 }
  if ($tx -match '^Figure \d+\.\d+:') { $prev = $p.Previous(1); if ($prev) { $prev.KeepWithNext = -1; $prev.Range.ParagraphFormat.KeepTogether = -1 } }
 }

 Snap
 # the certificate logo sits just before the "Certificate" heading: start the page at the logo
 $iCert = FindPara '^Certificate$' 1
 for ($j = $iCert - 1; $j -gt 1; $j--) {
  $pp = Para $j
  if ($pp.Range.InlineShapes.Count -gt 0) { (Para $iCert).PageBreakBefore = 0; $pp.PageBreakBefore = -1; break }
  if ((Norm $pp.Range.Text)) { break }
 }
 # title page: restore the line breaks lost in conversion
 foreach ($pair in @(@('2310110697) Shashwat Rajan', '2310110697)^lShashwat Rajan'), @('Engineering Panel 3', 'Engineering^lPanel 3'))) {
  $f = $d.Content.Find; $f.ClearFormatting(); $f.Replacement.ClearFormatting()
  $null = $f.Execute($pair[0], $true, $false, $false, $false, $false, $true, 0, $false, $pair[1], 1)
 }

 Snap
 # locate list blocks
 $iC = FindPara '^Contents$' 1; $iT = FindPara '^List of Tables$' ($iC+1); $iF = FindPara '^List of Figures$' ($iT+1); $iA = FindPara '^List of Abbreviations$' ($iF+1)
 $iBody = FindPara '^Chapter 1$' ($iA+1)
 if ($iC -lt 0 -or $iT -lt 0 -or $iF -lt 0 -or $iA -lt 0 -or $iBody -lt 0) { throw "list headings not found" }

 # captions (text after 'Table x.y: ')
 $caps = @(); for ($i=$iBody; $i -lt $script:T.Count; $i++) { $tx = $script:T[$i]; if ($tx -match '^(Table|Figure) (\d+\.\d+): (.*)$') { $caps += ,@($matches[1], $matches[2], $matches[3], $i) } }

 # replace the three list blocks (bottom-up so indices stay valid); placeholder text first, numbers filled later
 function Rebuild([int]$hIdx, [int]$nextIdx, [string[]]$lines) {
  $r = $d.Range((Para ($hIdx+1)).Range.Start, (Para $nextIdx).Range.Start - 0)
  $r.Text = ($lines -join "`r") + "`r"
 }
 $figLines = @(); $tabLines = @()
 foreach ($c in $caps) { $l = "$($c[1])`t$($c[2])`t#"; if ($c[0] -eq 'Table') { $tabLines += $l } else { $figLines += $l } }
 $tocLines = @('List of Tables`t#','List of Figures`t#','List of Abbreviations`t#','Abstract`t#') | ForEach-Object { $_ -replace '`t',"`t" }
 $n1=0;$n2=0;$n3=0
 foreach ($e in $toc) { switch ($e[0]) { 1 { $n1++; $n2=0; $tocLines += "$n1`t$($e[1])`t#" } 2 { $n2++; $n3=0; $tocLines += "$n1.$n2`t$($e[1])`t#" } 3 { $n3++; $tocLines += "$n1.$n2.$n3`t$($e[1])`t#" } } }
 $tocLines += "Bibliography`t#"
 Rebuild $iF $iA $figLines
 Rebuild $iT $iF $tabLines
 Rebuild $iC $iT $tocLines

 # format the rebuilt entries
 Snap
 $iC = FindPara '^Contents$' 1; $iT = FindPara '^List of Tables$' ($iC+1); $iF = FindPara '^List of Figures$' ($iT+1); $iA = FindPara '^List of Abbreviations$' ($iF+1)
 $entries = @()
 foreach ($blk in @(@($iC,$iT,'toc'),@($iT,$iF,'lot'),@($iF,$iA,'lof'))) {
  for ($i=$blk[0]+1; $i -lt $blk[1]; $i++) {
   $p = Para $i; $tx = $p.Range.Text -replace '[\r\a]',''
   if (-not $tx.Trim()) { continue }
   $p.Range.Font.Name = 'Calibri'; $p.Range.Font.Size = 11; $p.Range.Font.Bold = 0
   $p.PageBreakBefore = 0; $p.KeepWithNext = 0; $p.SpaceBefore = 0; $p.SpaceAfter = 3; $p.LineSpacingRule = 0
   $p.TabStops.ClearAll()
   $parts = $tx -split "`t"
   $lvl = if ($blk[2] -ne 'toc') { 9 } elseif ($parts.Count -eq 2) { 0 } else { ($parts[0].Split('.')).Count }
   switch ($lvl) {
    0 { $p.LeftIndent = 0; $p.FirstLineIndent = 0; $p.Range.Font.Bold = -1; $p.SpaceBefore = 4; $p.TabStops.Add($textW, 2, 0) | Out-Null }
    1 { $p.LeftIndent = 22; $p.FirstLineIndent = -22; $p.Range.Font.Bold = -1; $p.SpaceBefore = 8; $p.TabStops.Add(22,0,0) | Out-Null; $p.TabStops.Add($textW, 2, 0) | Out-Null }
    2 { $p.LeftIndent = 58; $p.FirstLineIndent = -36; $p.TabStops.Add(58,0,0) | Out-Null; $p.TabStops.Add($textW, 2, 1) | Out-Null }
    3 { $p.LeftIndent = 104; $p.FirstLineIndent = -46; $p.TabStops.Add(104,0,0) | Out-Null; $p.TabStops.Add($textW, 2, 1) | Out-Null }
    9 { $p.LeftIndent = 36; $p.FirstLineIndent = -36; $p.TabStops.Add(36,0,0) | Out-Null; $p.TabStops.Add($textW, 2, 1) | Out-Null }
   }
   $entries += ,@($i, $blk[2], $parts)
  }
 }

 # fill page numbers from the layout (twice: the list lengths can shift front-matter pages)
 for ($pass=0; $pass -lt 2; $pass++) {
  $d.Repaginate()
  Snap
  $iBody = FindPara '^Chapter 1$' 1
  $cursor = $iBody
  foreach ($e in $entries) {
   $p = Para $e[0]; $parts = $e[2]; $target = $null
   if ($e[1] -eq 'toc') {
    $title = $parts[$parts.Count-2]
    if ($parts.Count -eq 2) { $target = FindPara ('^' + [regex]::Escape($title) + '$') 1 }
    else {
     $num = $parts[0]; $esc = [regex]::Escape($title)
     if ($num -notmatch '\.') { $target = FindPara ('^' + $esc + '$') $cursor }
     else { $target = FindPara ('^(' + [regex]::Escape($num) + ' )?' + $esc + '$') $cursor }
     if ($target -gt 0) { $cursor = $target }
    }
   } else {
    $kind = if ($e[1] -eq 'lot') { 'Table' } else { 'Figure' }
    $target = FindPara ('^' + $kind + ' ' + [regex]::Escape($parts[0]) + ':') $iBody
   }
   if ($target -lt 0) { throw "not found: $($parts -join ' | ')" }
   $pg = PageOf (Para $target).Range
   $r = $p.Range; $txt = $r.Text; $k = $txt.LastIndexOf("`t")
   $nr = $d.Range($r.Start + $k + 1, $r.End - 1); $nr.Text = $pg
  }
 }
 $d.Save()
 "pages: " + $d.ComputeStatistics(2)
 $d.Close($false)
} finally { $w.Quit() }
