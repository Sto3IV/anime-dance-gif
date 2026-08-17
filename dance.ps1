# Audio-Reactive Anime Dancer -- PowerShell launcher.
#
# Dot-source this from your $PROFILE, or paste the function into it:
#
#     . "$HOME\.config\fastfetch\anime-dance-gif\dance.ps1"
#
# Then `dance` opens the window. See README.md for the flags.

function dance {
    param(
        [switch]$Ascii,      # legacy half-block ANSI renderer, in the terminal
        [double]$Scale = 2.0,# multiplier on the source GIF size
        [switch]$NoHud,      # start with the label + spectrum hidden
        [switch]$NoTopmost   # do not keep the window above others
    )

    $root = Split-Path -Parent $PSCommandPath

    if ($Ascii) {
        $script = Join-Path $root "anime_rave_dancer.py"
        if (Get-Command wt.exe -ErrorAction SilentlyContinue) {
            wt.exe -w new --title "Audio-Reactive Anime Dancer (ASCII)" pwsh -NoExit -Command "python '$script'"
        } else {
            python $script
        }
        return
    }

    $script = Join-Path $root "anime_rave_dancer_gui.py"
    # InvariantCulture: on a comma-decimal locale "2,5" would reach argparse and
    # fail to parse as a float.
    $params = @($script, '--scale', $Scale.ToString([cultureinfo]::InvariantCulture))
    if ($NoHud)     { $params += '--no-hud' }
    if ($NoTopmost) { $params += '--no-topmost' }

    # pythonw.exe is the /SUBSYSTEM:WINDOWS build, so Windows never allocates a
    # console. -WindowStyle Hidden still creates one and merely hides it, and a
    # full stdout buffer on that hidden console can block the process.
    $pythonw = (Get-Command pythonw.exe -ErrorAction SilentlyContinue).Source
    if ($pythonw) {
        Start-Process -FilePath $pythonw -ArgumentList $params
    } else {
        Start-Process -FilePath 'python' -ArgumentList $params -WindowStyle Hidden
    }
}

Set-Alias -Name Show-AnimeDancer -Value dance
