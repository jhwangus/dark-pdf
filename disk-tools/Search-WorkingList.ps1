<#
.SYNOPSIS
    Part 3 (PowerShell 5.1+): Scan files from a working list for a search string.

.DESCRIPTION
    Pure Windows PowerShell 5.1+ scanner (using built-in .NET BCL classes, zero
    external modules) designed for full parity with search_working_list.py.
    Searches filenames (short-circuiting without reading disk) and file contents
    across plain text (UTF-8/UTF-16/CP1252), OOXML/ODF archives (.docx, .xlsx,
    .pptx, .odt, .ods, .odp), and best-effort PDF streams (.pdf; plain and
    FlateDecode streams).

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File disk-tools\Search-WorkingList.ps1 working-list.txt "budget"
    powershell -ExecutionPolicy Bypass -File disk-tools\Search-WorkingList.ps1 working-list.txt "invoice" -OutputPath hits.txt -ThrottleLimit 4
#>

[CmdletBinding()]
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$WorkingList,

    [Parameter(Mandatory = $true, Position = 1)]
    [string]$Query,

    [Parameter(Position = 2)]
    [string]$OutputPath = "",

    [switch]$CaseSensitive,
    [switch]$Regex,
    [switch]$MatchFullPath,
    [double]$MaxSizeMB = 50.0,
    [int]$ThrottleLimit = 1,
    [switch]$VerboseOutput,
    [switch]$Quiet,
    [switch]$JsonStats
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if ($ThrottleLimit -lt 1) {
    [Console]::Error.WriteLine("[ERROR] -ThrottleLimit must be >= 1")
    exit 2
}
if ($MaxSizeMB -lt 0) {
    [Console]::Error.WriteLine("[ERROR] -MaxSizeMB must be >= 0")
    exit 2
}
if (-not [System.IO.File]::Exists($WorkingList)) {
    [Console]::Error.WriteLine("[ERROR] Working list file not found: $WorkingList")
    exit 1
}

if ([string]::IsNullOrWhiteSpace($OutputPath)) {
    $today = (Get-Date).ToString("yyyy-MM-dd")
    $OutputPath = [System.IO.Path]::Combine((Get-Location).Path, "search-results-$today.txt")
}

# Validate regex early before spawning workers
if ($Regex) {
    try {
        $rxOpts = [System.Text.RegularExpressions.RegexOptions]::Compiled
        if (-not $CaseSensitive) {
            $rxOpts = $rxOpts -bor [System.Text.RegularExpressions.RegexOptions]::IgnoreCase
        }
        $null = [System.Text.RegularExpressions.Regex]::new($Query, $rxOpts)
    } catch {
        [Console]::Error.WriteLine("[ERROR] Invalid regular expression: $($_.Exception.Message)")
        exit 1
    }
}

# Worker scriptblock used both sequentially (in-process) and inside RunspacePool
$WorkerChunkScript = {
    param(
        [string[]]$Paths,
        [string]$QueryStr,
        [bool]$IsCaseSensitive,
        [bool]$IsRegex,
        [bool]$IsMatchFullPath,
        [long]$MaxBytes
    )

    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    Add-Type -AssemblyName System.Xml

    $officeExts = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
    foreach ($e in @('.docx', '.xlsx', '.pptx', '.odt', '.ods', '.odp')) {
        $null = $officeExts.Add($e)
    }

    $binaryExts = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
    foreach ($e in @(
        '.exe', '.dll', '.sys', '.bin', '.so', '.dylib', '.obj', '.o', '.lib', '.pdb',
        '.msi', '.cab', '.iso', '.img', '.vhd', '.vhdx', '.vmdk',
        '.zip', '.7z', '.rar', '.gz', '.bz2', '.xz', '.tar', '.tgz',
        '.png', '.jpg', '.jpeg', '.gif', '.bmp', '.ico', '.webp', '.tif', '.tiff', '.psd', '.heic',
        '.mp3', '.wav', '.flac', '.ogg', '.aac', '.m4a',
        '.mp4', '.mkv', '.avi', '.mov', '.wmv', '.webm',
        '.ttf', '.otf', '.woff', '.woff2', '.eot',
        '.pyc', '.pyd', '.class', '.jar', '.wasm',
        '.sqlite', '.db', '.mdb', '.accdb', '.lnk', '.dat', '.pak'
    )) {
        $null = $binaryExts.Add($e)
    }

    $xmlBlockTags = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
    foreach ($t in @('p', 'row', 'si', 'tr', 'br')) {
        $null = $xmlBlockTags.Add($t)
    }

    $compiledRegex = $null
    $strComparison = if ($IsCaseSensitive) {
        [System.StringComparison]::Ordinal
    } else {
        [System.StringComparison]::OrdinalIgnoreCase
    }

    if ($IsRegex) {
        $opts = [System.Text.RegularExpressions.RegexOptions]::Compiled
        if (-not $IsCaseSensitive) {
            $opts = $opts -bor [System.Text.RegularExpressions.RegexOptions]::IgnoreCase
        }
        $compiledRegex = [System.Text.RegularExpressions.Regex]::new($QueryStr, $opts)
    }

    $utf8Strict = [System.Text.UTF8Encoding]::new($false, $true)
    $utf8Replace = [System.Text.UTF8Encoding]::new($false, $false)
    $cp1252 = [System.Text.Encoding]::GetEncoding(1252)
    $latin1 = [System.Text.Encoding]::GetEncoding(28591)
    $utf16LE = [System.Text.UnicodeEncoding]::new($false, $false)
    $utf16BE = [System.Text.UnicodeEncoding]::new($true, $false)

    $pdfStreamRx = [System.Text.RegularExpressions.Regex]::new(
        'stream\r?\n(.*?)\r?\n?endstream',
        ([System.Text.RegularExpressions.RegexOptions]::Singleline -bor [System.Text.RegularExpressions.RegexOptions]::Compiled)
    )
    $pdfBtEtRx = [System.Text.RegularExpressions.Regex]::new(
        '\bBT\b(.*?)\bET\b',
        ([System.Text.RegularExpressions.RegexOptions]::Singleline -bor [System.Text.RegularExpressions.RegexOptions]::Compiled)
    )
    $pdfImageFilters = @('/DCTDecode', '/JPXDecode', '/CCITTFaxDecode', '/JBIG2Decode')

    function Test-TextMatch {
        param([string]$Text)
        if ([string]::IsNullOrEmpty($Text)) { return $false }
        if ($null -ne $compiledRegex) {
            return $compiledRegex.IsMatch($Text)
        }
        return ($Text.IndexOf($QueryStr, $strComparison) -ge 0)
    }

    function ConvertTo-ExtendedPath {
        param([string]$InputPath)
        if ($InputPath.StartsWith('\\?\')) { return $InputPath }
        $full = [System.IO.Path]::GetFullPath($InputPath)
        if ($full.StartsWith('\\')) {
            return '\\?\UNC\' + $full.Substring(2)
        }
        return '\\?\' + $full
    }

    function Test-TargetOfficeXml {
        param([string]$Ext, [string]$MemberName)
        $name = $MemberName.Replace('\', '/').ToLowerInvariant()
        if (-not $name.EndsWith('.xml')) { return $false }
        switch ($Ext) {
            '.docx' {
                if ($name -eq 'word/document.xml' -or $name -eq 'word/footnotes.xml' -or
                    $name -eq 'word/endnotes.xml' -or $name -eq 'word/comments.xml') {
                    return $true
                }
                return ($name.StartsWith('word/header') -or $name.StartsWith('word/footer'))
            }
            '.xlsx' {
                return ($name -eq 'xl/sharedstrings.xml' -or
                        $name.StartsWith('xl/worksheets/') -or
                        $name.StartsWith('xl/comments'))
            }
            '.pptx' {
                return ($name.StartsWith('ppt/slides/') -or
                        $name.StartsWith('ppt/notesslides/') -or
                        $name.StartsWith('ppt/comments/'))
            }
            default {
                return ($name -eq 'content.xml' -or $name -eq 'styles.xml')
            }
        }
    }

    function Extract-XmlTextFromStream {
        param([System.IO.Stream]$Stream)
        $sb = [System.Text.StringBuilder]::new()
        $settings = [System.Xml.XmlReaderSettings]::new()
        $settings.DtdProcessing = [System.Xml.DtdProcessing]::Ignore
        $settings.XmlResolver = $null
        $settings.CheckCharacters = $false
        $reader = $null
        try {
            $reader = [System.Xml.XmlReader]::Create($Stream, $settings)
            while ($reader.Read()) {
                $nt = $reader.NodeType
                if ($nt -eq [System.Xml.XmlNodeType]::Element) {
                    $ln = $reader.LocalName
                    if ($ln.Equals('tab', [System.StringComparison]::OrdinalIgnoreCase)) {
                        $null = $sb.Append("`t")
                    } elseif ($ln.Equals('br', [System.StringComparison]::OrdinalIgnoreCase)) {
                        $null = $sb.Append("`n")
                    }
                } elseif ($nt -eq [System.Xml.XmlNodeType]::Text -or
                          $nt -eq [System.Xml.XmlNodeType]::CDATA -or
                          $nt -eq [System.Xml.XmlNodeType]::SignificantWhitespace) {
                    $null = $sb.Append($reader.Value)
                } elseif ($nt -eq [System.Xml.XmlNodeType]::EndElement) {
                    if ($xmlBlockTags.Contains($reader.LocalName)) {
                        $null = $sb.Append("`n")
                    }
                }
            }
        } catch {
            return ""
        } finally {
            if ($null -ne $reader) { $reader.Dispose() }
        }
        return $sb.ToString()
    }

    function Search-OfficeArchive {
        param([string]$OpenPath, [string]$Ext)
        $fs = $null
        $zip = $null
        try {
            $fs = [System.IO.File]::Open($OpenPath, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
            $zip = [System.IO.Compression.ZipArchive]::new($fs, [System.IO.Compression.ZipArchiveMode]::Read)
            foreach ($entry in $zip.Entries) {
                if ($entry.FullName.EndsWith('/')) { continue }
                if (-not (Test-TargetOfficeXml -Ext $Ext -MemberName $entry.FullName)) { continue }
                $es = $null
                try {
                    $es = $entry.Open()
                    $text = Extract-XmlTextFromStream -Stream $es
                    if (Test-TextMatch -Text $text) {
                        return $true
                    }
                } catch {
                    continue
                } finally {
                    if ($null -ne $es) { $es.Dispose() }
                }
            }
        } catch {
            return $false
        } finally {
            if ($null -ne $zip) { $zip.Dispose() }
            if ($null -ne $fs) { $fs.Dispose() }
        }
        return $false
    }

    function Expand-ZlibBytes {
        param([byte[]]$Data)
        if ($Data.Length -lt 2) { return $null }
        foreach ($offset in @(2, 0)) {
            if ($Data.Length -le $offset) { continue }
            $msIn = $null
            $ds = $null
            $msOut = $null
            try {
                $msIn = [System.IO.MemoryStream]::new($Data, $offset, ($Data.Length - $offset))
                $ds = [System.IO.Compression.DeflateStream]::new($msIn, [System.IO.Compression.CompressionMode]::Decompress)
                $msOut = [System.IO.MemoryStream]::new()
                $ds.CopyTo($msOut)
                return $msOut.ToArray()
            } catch {
                # Try fallback offset
            } finally {
                if ($null -ne $msOut) { $msOut.Dispose() }
                if ($null -ne $ds) { $ds.Dispose() }
                if ($null -ne $msIn) { $msIn.Dispose() }
            }
        }
        return $null
    }

    function Extract-PdfBtText {
        param([string]$StreamText)
        $sb = [System.Text.StringBuilder]::new()
        $btMatches = $pdfBtEtRx.Matches($StreamText)
        foreach ($m in $btMatches) {
            $block = $m.Groups[1].Value
            $len = $block.Length
            $i = 0
            $inArray = $false
            while ($i -lt $len) {
                $ch = $block[$i]
                if ($ch -eq '[') {
                    $inArray = $true
                    $i++
                } elseif ($ch -eq ']') {
                    $inArray = $false
                    $null = $sb.Append(' ')
                    $i++
                } elseif ($ch -eq '(') {
                    $bytesOut = [System.Collections.Generic.List[byte]]::new()
                    $i++
                    $depth = 1
                    while ($i -lt $len -and $depth -gt 0) {
                        $c = $block[$i]
                        if ($c -eq '\') {
                            $i++
                            if ($i -ge $len) { break }
                            $esc = $block[$i]
                            switch ($esc) {
                                'n' { $bytesOut.Add(0x0A) }
                                'r' { $bytesOut.Add(0x0D) }
                                't' { $bytesOut.Add(0x09) }
                                'b' { $bytesOut.Add(0x08) }
                                'f' { $bytesOut.Add(0x0C) }
                                '(' { $bytesOut.Add(0x28) }
                                ')' { $bytesOut.Add(0x29) }
                                '\' { $bytesOut.Add(0x5C) }
                                "`r" {
                                    if (($i + 1) -lt $len -and $block[$i + 1] -eq "`n") { $i++ }
                                }
                                "`n" { }
                                default {
                                    if ($esc -ge '0' -and $esc -le '7') {
                                        $oct = [string]$esc
                                        for ($k = 0; $k -lt 2; $k++) {
                                            if (($i + 1) -lt $len -and $block[$i + 1] -ge '0' -and $block[$i + 1] -le '7') {
                                                $i++
                                                $oct += $block[$i]
                                            } else {
                                                break
                                            }
                                        }
                                        $bytesOut.Add([byte]([Convert]::ToInt32($oct, 8) -band 0xFF))
                                    } else {
                                        $bytesOut.Add([byte]([int]$esc -band 0xFF))
                                    }
                                }
                            }
                        } elseif ($c -eq '(') {
                            $depth++
                            $bytesOut.Add(0x28)
                        } elseif ($c -eq ')') {
                            $depth--
                            if ($depth -gt 0) { $bytesOut.Add(0x29) }
                        } else {
                            $bytesOut.Add([byte]([int]$c -band 0xFF))
                        }
                        $i++
                    }
                    if ($bytesOut.Count -gt 0) {
                        $null = $sb.Append($cp1252.GetString($bytesOut.ToArray()))
                    }
                    if (-not $inArray) { $null = $sb.Append(' ') }
                } elseif ($ch -eq '<') {
                    if (($i + 1) -lt $len -and $block[$i + 1] -eq '<') {
                        $i += 2
                    } else {
                        $endIdx = $block.IndexOf('>', $i + 1)
                        if ($endIdx -lt 0) { break }
                        $hexRaw = $block.Substring($i + 1, $endIdx - $i - 1) -replace '\s+', ''
                        if (($hexRaw.Length % 2) -eq 1) { $hexRaw += '0' }
                        if ($hexRaw.Length -gt 0) {
                            try {
                                $byteCount = $hexRaw.Length / 2
                                $hexBytes = New-Object byte[] $byteCount
                                for ($bIdx = 0; $bIdx -lt $byteCount; $bIdx++) {
                                    $hexBytes[$bIdx] = [Convert]::ToByte($hexRaw.Substring($bIdx * 2, 2), 16)
                                }
                                if ($hexBytes.Length -ge 2 -and $hexBytes[0] -eq 0xFE -and $hexBytes[1] -eq 0xFF) {
                                    $null = $sb.Append($utf16BE.GetString($hexBytes, 2, $hexBytes.Length - 2))
                                } else {
                                    $null = $sb.Append($cp1252.GetString($hexBytes))
                                }
                            } catch {
                                # Ignore malformed hex tokens
                            }
                        }
                        if (-not $inArray) { $null = $sb.Append(' ') }
                        $i = $endIdx + 1
                    }
                } else {
                    $i++
                }
            }
            $null = $sb.Append("`n")
        }
        return $sb.ToString()
    }

    function Search-PdfBytes {
        param([byte[]]$RawBytes)
        $latinText = $latin1.GetString($RawBytes)
        $streamMatches = $pdfStreamRx.Matches($latinText)
        foreach ($m in $streamMatches) {
            $hdrStart = [Math]::Max(0, $m.Index - 320)
            $hdr = $latinText.Substring($hdrStart, $m.Index - $hdrStart)
            $isImage = $false
            foreach ($flt in $pdfImageFilters) {
                if ($hdr.IndexOf($flt, [System.StringComparison]::Ordinal) -ge 0) {
                    $isImage = $true
                    break
                }
            }
            if ($isImage) { continue }

            $grp = $m.Groups[1]
            $decodedText = $null
            if ($hdr.IndexOf('/FlateDecode', [System.StringComparison]::Ordinal) -ge 0 -or
                $hdr.IndexOf('/Fl', [System.StringComparison]::Ordinal) -ge 0) {
                $slice = New-Object byte[] $grp.Length
                [System.Buffer]::BlockCopy($RawBytes, $grp.Index, $slice, 0, $grp.Length)
                $expanded = Expand-ZlibBytes -Data $slice
                if ($null -ne $expanded -and $expanded.Length -gt 0) {
                    $decodedText = $latin1.GetString($expanded)
                }
            } elseif ($grp.Value.IndexOf('BT', [System.StringComparison]::Ordinal) -ge 0) {
                $decodedText = $grp.Value
            }

            if ($null -ne $decodedText -and $decodedText.IndexOf('BT', [System.StringComparison]::Ordinal) -ge 0) {
                $extracted = Extract-PdfBtText -StreamText $decodedText
                if (Test-TextMatch -Text $extracted) {
                    return $true
                }
            }
        }
        return $false
    }

    function Decode-PlainTextBytes {
        param([byte[]]$RawBytes)
        $n = $RawBytes.Length
        if ($n -ge 2 -and $RawBytes[0] -eq 0xFF -and $RawBytes[1] -eq 0xFE) {
            return $utf16LE.GetString($RawBytes, 2, $n - 2)
        }
        if ($n -ge 2 -and $RawBytes[0] -eq 0xFE -and $RawBytes[1] -eq 0xFF) {
            return $utf16BE.GetString($RawBytes, 2, $n - 2)
        }
        if ($n -ge 3 -and $RawBytes[0] -eq 0xEF -and $RawBytes[1] -eq 0xBB -and $RawBytes[2] -eq 0xBF) {
            $sniffLen = [Math]::Min(8192, $n - 3)
            for ($idx = 3; $idx -lt (3 + $sniffLen); $idx++) {
                if ($RawBytes[$idx] -eq 0) { return $null }
            }
            return $utf8Replace.GetString($RawBytes, 3, $n - 3)
        }

        $sniffEnd = [Math]::Min(8192, $n)
        for ($idx = 0; $idx -lt $sniffEnd; $idx++) {
            if ($RawBytes[$idx] -eq 0) { return $null }
        }
        try {
            return $utf8Strict.GetString($RawBytes)
        } catch {
            return $cp1252.GetString($RawBytes)
        }
    }

    $results = [System.Collections.Generic.List[psobject]]::new($Paths.Length)
    foreach ($p in $Paths) {
        $targetName = if ($IsMatchFullPath) { $p } else { [System.IO.Path]::GetFileName($p) }
        if (Test-TextMatch -Text $targetName) {
            $results.Add([pscustomobject]@{
                Path = $p; Matched = $true; MatchSource = 'filename';
                BytesRead = [long]0; Status = 'matched'; ErrorMessage = ''
            })
            continue
        }

        $openPath = ConvertTo-ExtendedPath -InputPath $p
        try {
            $fi = [System.IO.FileInfo]::new($openPath)
            if (-not $fi.Exists) {
                $results.Add([pscustomobject]@{
                    Path = $p; Matched = $false; MatchSource = '';
                    BytesRead = [long]0; Status = 'error';
                    ErrorMessage = "Cannot access ${p}: File not found"
                })
                continue
            }
            $fileSize = $fi.Length
        } catch {
            $results.Add([pscustomobject]@{
                Path = $p; Matched = $false; MatchSource = '';
                BytesRead = [long]0; Status = 'error';
                ErrorMessage = "Cannot access ${p}: $($_.Exception.Message)"
            })
            continue
        }

        if ($MaxBytes -gt 0 -and $fileSize -gt $MaxBytes) {
            $results.Add([pscustomobject]@{
                Path = $p; Matched = $false; MatchSource = '';
                BytesRead = [long]0; Status = 'skipped_size'; ErrorMessage = ''
            })
            continue
        }
        if ($fileSize -eq 0) {
            $results.Add([pscustomobject]@{
                Path = $p; Matched = $false; MatchSource = '';
                BytesRead = [long]0; Status = 'unmatched'; ErrorMessage = ''
            })
            continue
        }

        $ext = [System.IO.Path]::GetExtension($p).ToLowerInvariant()
        if ($binaryExts.Contains($ext)) {
            $results.Add([pscustomobject]@{
                Path = $p; Matched = $false; MatchSource = '';
                BytesRead = [long]0; Status = 'skipped_binary'; ErrorMessage = ''
            })
            continue
        }

        if ($officeExts.Contains($ext)) {
            $hit = Search-OfficeArchive -OpenPath $openPath -Ext $ext
            $results.Add([pscustomobject]@{
                Path = $p; Matched = $hit;
                MatchSource = $(if ($hit) { 'content' } else { '' });
                BytesRead = [long]$fileSize;
                Status = $(if ($hit) { 'matched' } else { 'unmatched' });
                ErrorMessage = ''
            })
            continue
        }

        try {
            $rawBytes = [System.IO.File]::ReadAllBytes($openPath)
        } catch {
            $results.Add([pscustomobject]@{
                Path = $p; Matched = $false; MatchSource = '';
                BytesRead = [long]0; Status = 'error';
                ErrorMessage = "Cannot read ${p}: $($_.Exception.Message)"
            })
            continue
        }

        if ($ext -eq '.pdf') {
            $hit = Search-PdfBytes -RawBytes $rawBytes
            $results.Add([pscustomobject]@{
                Path = $p; Matched = $hit;
                MatchSource = $(if ($hit) { 'content' } else { '' });
                BytesRead = [long]$rawBytes.Length;
                Status = $(if ($hit) { 'matched' } else { 'unmatched' });
                ErrorMessage = ''
            })
            continue
        }

        $decoded = Decode-PlainTextBytes -RawBytes $rawBytes
        if ($null -eq $decoded) {
            $results.Add([pscustomobject]@{
                Path = $p; Matched = $false; MatchSource = '';
                BytesRead = [long]$rawBytes.Length;
                Status = 'skipped_binary'; ErrorMessage = ''
            })
            continue
        }

        $hit = Test-TextMatch -Text $decoded
        $results.Add([pscustomobject]@{
            Path = $p; Matched = $hit;
            MatchSource = $(if ($hit) { 'content' } else { '' });
            BytesRead = [long]$rawBytes.Length;
            Status = $(if ($hit) { 'matched' } else { 'unmatched' });
            ErrorMessage = ''
        })
    }
    return ,$results
}

$stopwatch = [System.Diagnostics.Stopwatch]::StartNew()

# Load & deduplicate working list preserving original order
$pathsList = [System.Collections.Generic.List[string]]::new()
$seenKeys = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)

$sr = [System.IO.StreamReader]::new($WorkingList, [System.Text.Encoding]::UTF8, $true)
try {
    while (-not $sr.EndOfStream) {
        $rawLine = $sr.ReadLine()
        if ([string]::IsNullOrWhiteSpace($rawLine)) { continue }
        if ($rawLine.StartsWith('#')) { continue }
        $cols = $rawLine.Split("`t")
        $candidate = if ($cols.Length -ge 2) { $cols[1].Trim() } else { $cols[0].Trim() }
        if ([string]::IsNullOrEmpty($candidate)) { continue }
        if ($seenKeys.Add($candidate)) {
            $pathsList.Add($candidate)
        }
    }
} finally {
    $sr.Dispose()
}

$allPaths = $pathsList.ToArray()
$maxBytes = [long]([Math]::Floor($MaxSizeMB * 1024.0 * 1024.0))
$allResults = [System.Collections.Generic.List[psobject]]::new($allPaths.Length)

if ($ThrottleLimit -gt 1 -and $allPaths.Length -gt 1) {
    $workerCount = [Math]::Min($ThrottleLimit, $allPaths.Length)
    $chunkCount = [Math]::Min($allPaths.Length, $workerCount * 4)
    $chunkSize = [int][Math]::Ceiling($allPaths.Length / [double]$chunkCount)

    $pool = [runspacefactory]::CreateRunspacePool(1, $workerCount)
    $pool.Open()
    $jobs = [System.Collections.Generic.List[psobject]]::new()
    try {
        for ($offset = 0; $offset -lt $allPaths.Length; $offset += $chunkSize) {
            $count = [Math]::Min($chunkSize, $allPaths.Length - $offset)
            $chunk = New-Object string[] $count
            [Array]::Copy($allPaths, $offset, $chunk, 0, $count)

            $ps = [powershell]::Create()
            $ps.RunspacePool = $pool
            $null = $ps.AddScript($WorkerChunkScript).
                AddArgument($chunk).
                AddArgument($Query).
                AddArgument([bool]$CaseSensitive).
                AddArgument([bool]$Regex).
                AddArgument([bool]$MatchFullPath).
                AddArgument($maxBytes)
            $handle = $ps.BeginInvoke()
            $jobs.Add([pscustomobject]@{ Pipe = $ps; Handle = $handle })
        }

        foreach ($job in $jobs) {
            $chunkOut = $job.Pipe.EndInvoke($job.Handle)
            foreach ($item in $chunkOut) {
                if ($item -is [System.Collections.IList]) {
                    foreach ($sub in $item) { $allResults.Add($sub) }
                } else {
                    $allResults.Add($item)
                }
            }
            $job.Pipe.Dispose()
        }
    } finally {
        $pool.Close()
        $pool.Dispose()
    }
} elseif ($allPaths.Length -gt 0) {
    $chunkOut = & $WorkerChunkScript $allPaths $Query ([bool]$CaseSensitive) ([bool]$Regex) ([bool]$MatchFullPath) $maxBytes
    foreach ($sub in $chunkOut) {
        $allResults.Add($sub)
    }
}

$matches = [System.Collections.Generic.List[string]]::new()
$filesScanned = 0
$matchedByFilename = 0
$matchedByContent = 0
$skippedBinary = 0
$skippedSize = 0
$errors = 0
[long]$bytesRead = 0

foreach ($res in $allResults) {
    $bytesRead += [long]$res.BytesRead
    switch ($res.Status) {
        'error' {
            $errors++
            if (-not $Quiet) {
                [Console]::Error.WriteLine("[WARN] $($res.ErrorMessage)")
            }
        }
        'skipped_binary' { $skippedBinary++ }
        'skipped_size'   { $skippedSize++ }
        default {
            $filesScanned++
            if ($res.Matched) {
                if ($res.MatchSource -eq 'filename') {
                    $matchedByFilename++
                } else {
                    $matchedByContent++
                }
                $matches.Add([string]$res.Path)
                if ($VerboseOutput -and -not $JsonStats) {
                    Write-Output "[$($res.MatchSource)] $($res.Path)"
                }
            }
        }
    }
}

$stopwatch.Stop()
$elapsed = $stopwatch.Elapsed.TotalSeconds

$outputWritten = $false
$resolvedOutput = $null
if ($matches.Count -gt 0) {
    $fullOut = [System.IO.Path]::GetFullPath($OutputPath)
    $parentDir = [System.IO.Path]::GetDirectoryName($fullOut)
    if (-not [string]::IsNullOrEmpty($parentDir) -and -not [System.IO.Directory]::Exists($parentDir)) {
        $null = [System.IO.Directory]::CreateDirectory($parentDir)
    }
    $tmpOut = "$fullOut.$([Guid]::NewGuid().ToString('N')).tmp"
    $utf8NoBom = [System.Text.UTF8Encoding]::new($false)
    try {
        $joined = ($matches -join "`n") + "`n"
        [System.IO.File]::WriteAllText($tmpOut, $joined, $utf8NoBom)
        if ([System.IO.File]::Exists($fullOut)) {
            [System.IO.File]::Delete($fullOut)
        }
        [System.IO.File]::Move($tmpOut, $fullOut)
    } catch {
        if ([System.IO.File]::Exists($tmpOut)) {
            [System.IO.File]::Delete($tmpOut)
        }
        throw
    }
    $outputWritten = $true
    $resolvedOutput = $fullOut
}

$safeElapsed = [Math]::Max($elapsed, 1e-9)
$filesPerSec = $allPaths.Length / $safeElapsed
$mbPerSec = ($bytesRead / (1024.0 * 1024.0)) / $safeElapsed

if ($JsonStats) {
    $payload = [ordered]@{
        engine              = 'powershell'
        workers             = $ThrottleLimit
        total_entries       = $allPaths.Length
        files_scanned       = $filesScanned
        matches_found       = $matches.Count
        matched_by_filename = $matchedByFilename
        matched_by_content  = $matchedByContent
        skipped_binary      = $skippedBinary
        skipped_size        = $skippedSize
        errors              = $errors
        bytes_read          = $bytesRead
        elapsed_seconds     = [Math]::Round($elapsed, 6)
        files_per_sec       = [Math]::Round($filesPerSec, 2)
        mb_per_sec          = [Math]::Round($mbPerSec, 2)
        output_written      = $outputWritten
        output_path         = $resolvedOutput
    }
    Write-Output ($payload | ConvertTo-Json -Compress)
} else {
    if ($outputWritten) {
        Write-Output "Matches written: $resolvedOutput"
    } else {
        Write-Output "0 matches found; no output file written."
    }
    Write-Output ("Entries: {0:N0} | Matches: {1:N0} (filename: {2:N0}, content: {3:N0}) | Skipped binary: {4:N0} | Skipped size: {5:N0} | Errors: {6:N0}" -f `
        $allPaths.Length, $matches.Count, $matchedByFilename, $matchedByContent, $skippedBinary, $skippedSize, $errors)
    Write-Output ("Elapsed: {0:F4}s | Throughput: {1:N1} files/s, {2:N2} MB/s" -f `
        $elapsed, $filesPerSec, $mbPerSec)
}
exit 0
