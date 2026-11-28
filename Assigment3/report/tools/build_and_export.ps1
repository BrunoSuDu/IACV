$ErrorActionPreference = "Stop"

$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$py = Join-Path $root ".venv\Scripts\python.exe"
& $py (Join-Path $PSScriptRoot "generate_report.py")
if ($LASTEXITCODE -ne 0) { throw "generate_report.py failed ($LASTEXITCODE)" }

# Find the file by pattern so this script stays ASCII-only (Windows PowerShell 5.1 reads BOM-less files as ANSI)
$docx = (Get-ChildItem (Join-Path $root "report") -Filter "*reconhecimento de identidade.docx").FullName
$pdf = [System.IO.Path]::ChangeExtension($docx, ".pdf")

# Update the TOC in Word and export the PDF (styles come from the Assignment 2 template)
$word = $null
$doc = $null
try {
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $doc = $word.Documents.Open($docx)
    foreach ($toc in $doc.TablesOfContents) { $toc.Update() }
    $doc.Repaginate()
    foreach ($toc in $doc.TablesOfContents) { $toc.UpdatePageNumbers() }
    Write-Host "PAGINAS=$($doc.ComputeStatistics(2))"
    $doc.Save()
    $doc.ExportAsFixedFormat($pdf, 17, $false, 0, 0, 1, 1, 0, $true, $true, 1, $true, $true, $false)
    Write-Host "PDF=$pdf"
}
finally {
    if ($doc -ne $null) { $doc.Close($false) | Out-Null }
    if ($word -ne $null) { $word.Quit() | Out-Null }
    [System.GC]::Collect()
    [System.GC]::WaitForPendingFinalizers()
}

& $py (Join-Path $PSScriptRoot "verify_report.py")
exit $LASTEXITCODE
