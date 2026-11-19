$ErrorActionPreference = 'Stop'
$docPath = (Get-Item -LiteralPath 'Assigment2\docs\.last_revision_qa\Reconhecimento de objetos e pesquisa de imagens.docx').FullName
$pdfPath = [IO.Path]::ChangeExtension($docPath, '.pdf')
$word = New-Object -ComObject Word.Application
try {
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $doc = $word.Documents.Open($docPath, $false, $false, $false)
    try {
        $doc.Repaginate()
        foreach ($toc in $doc.TablesOfContents) { $toc.Update() }
        $doc.Repaginate()
        foreach ($toc in $doc.TablesOfContents) { $toc.UpdatePageNumbers() }
        $doc.Save()
        $doc.ExportAsFixedFormat($pdfPath, 17, $false, 0, 0, 1, 1, 0, $true, $true, 1, $true, $true, $false)
        'Pages=' + $doc.ComputeStatistics(2)
    } finally {
        $doc.Close(0)
    }
} finally {
    $word.Quit(0)
}
