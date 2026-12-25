# Records the voices that come with Windows reading four texts, without any network.
#   powershell -File research/windows_voices.ps1 $HOME\voicecheck-data\installed
param([Parameter(Mandatory = $true)][string]$Output)
$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force $Output | Out-Null

$texts = @{
  'en' = @(
    'Good morning everyone, and thank you for joining us today. Before we begin, I would like to say a few words about the schedule. We will start with a short presentation, then we will take questions, and finally we will split into small groups to work on the exercises.',
    'The train was late again this morning, so I walked along the river and watched the boats go by. It had rained during the night, and the whole city smelled of wet leaves. By the time I reached the office, everybody had already gone to the meeting room.',
    'Hello, this is a message about your appointment on Thursday. The office will be closed in the afternoon, so we need to move it to another day. Please call us back when you can, and tell us whether Friday morning would work for you.',
    'If you want to bake good bread, you need patience more than anything else. Mix the flour with warm water, add the salt and the yeast, and let the dough rest for an hour. After that, fold it gently, and wait until it has doubled in size.'
  )
  'fr' = @(
    'Bonjour a tous, et merci de nous rejoindre aujourd''hui. Avant de commencer, je voudrais dire quelques mots sur le programme. Nous ferons d''abord une courte presentation, puis nous prendrons vos questions, et enfin nous travaillerons en petits groupes.',
    'Le train est encore arrive en retard ce matin, alors j''ai marche le long de la riviere en regardant passer les bateaux. Il avait plu pendant la nuit, et toute la ville sentait les feuilles mouillees. Quand je suis arrive au bureau, la reunion avait deja commence.',
    'Bonjour, je vous appelle au sujet de votre rendez-vous de jeudi. Le bureau sera ferme dans l''apres-midi, il faut donc le deplacer. Rappelez-nous quand vous le pourrez, et dites-nous si vendredi matin vous conviendrait.',
    'Pour faire du bon pain, il faut surtout de la patience. Melangez la farine avec de l''eau tiede, ajoutez le sel et la levure, puis laissez reposer la pate une heure. Ensuite, repliez-la doucement, et attendez qu''elle ait double de volume.'
  )
}

Add-Type -AssemblyName System.Runtime.WindowsRuntime
[void][Windows.Media.SpeechSynthesis.SpeechSynthesizer, Windows.Media.SpeechSynthesis, ContentType = WindowsRuntime]
[void][Windows.Storage.Streams.DataReader, Windows.Storage.Streams, ContentType = WindowsRuntime]
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Wait-Operation($operation, [type]$type) {
  $t = $asTask.MakeGenericMethod($type).Invoke($null, @($operation)); [void]$t.Wait(-1); $t.Result
}

$synthesizer = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer
foreach ($voice in [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices) {
  $language = $voice.Language.Substring(0, 2)
  if (-not $texts.ContainsKey($language)) { continue }
  $synthesizer.Voice = $voice
  $name = ($voice.DisplayName -replace '^Microsoft\s+', '' -replace '\s.*$', '').ToLower()
  for ($i = 0; $i -lt $texts[$language].Count; $i++) {
    $stream = Wait-Operation ($synthesizer.SynthesizeTextToStreamAsync($texts[$language][$i])) ([Windows.Media.SpeechSynthesis.SpeechSynthesisStream])
    $reader = New-Object Windows.Storage.Streams.DataReader($stream.GetInputStreamAt(0))
    [void](Wait-Operation ($reader.LoadAsync([uint32]$stream.Size)) ([uint32]))
    $bytes = New-Object byte[] $stream.Size
    $reader.ReadBytes($bytes)
    [System.IO.File]::WriteAllBytes((Join-Path $Output "win-$language-$name-$i.wav"), $bytes)
  }
  "$name ($($voice.Language)) : $($texts[$language].Count) clips"
}
