$ErrorActionPreference='Stop'
$base='F:\resnet18_voc_seg\outputs\btn2\work'
$file=Join-Path $base 'toc-current-qa.docx'
$word=New-Object -ComObject Word.Application
$word.Visible=$false
$word.DisplayAlerts=0
try {
 $doc=$word.Documents.Open($file,$false,$false)
 $doc.Repaginate()
 foreach($toc in $doc.TablesOfContents){$toc.UpdatePageNumbers()}
 $doc.Repaginate()
 $doc.Save()
 $doc.ExportAsFixedFormat((Join-Path $base 'toc-current-qa.pdf'),17)
 Write-Output ('Pages: '+$doc.ComputeStatistics(2))
 $doc.Close(0)
}finally{$word.Quit();[System.Runtime.InteropServices.Marshal]::ReleaseComObject($word)|Out-Null}
