param([string]$InputDoc,[string]$OutputPdf,[switch]$Update)
$ErrorActionPreference='Stop'
$InputDoc=(Resolve-Path -LiteralPath $InputDoc).ProviderPath
$OutputPdf=[System.IO.Path]::GetFullPath($OutputPdf)
$word=New-Object -ComObject Word.Application
$word.Visible=$false
$word.DisplayAlerts=0
try {
  $doc=$word.Documents.Open($InputDoc,$false,(!$Update.IsPresent))
  if($Update) {
    $doc.Fields.Update() | Out-Null
    foreach($toc in $doc.TablesOfContents) {
      $toc.Update()
      $toc.Range.Font.Name='Times New Roman'
      $toc.Range.Font.Size=11
      $toc.Range.Font.Bold=0
      $toc.Range.Font.Italic=0
      $toc.Range.ParagraphFormat.SpaceBefore=0
      $toc.Range.ParagraphFormat.SpaceAfter=3
      $toc.Range.ParagraphFormat.LineSpacingRule=0
    }
    $doc.Repaginate()
    foreach($toc in $doc.TablesOfContents) {$toc.UpdatePageNumbers()}
    $doc.Repaginate()
    $doc.Save()
  }
  $doc.ExportAsFixedFormat($OutputPdf,17)
  Write-Output ('Pages: '+$doc.ComputeStatistics(2))
  $doc.Close(0)
} finally {
  $word.Quit()
  [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
}
