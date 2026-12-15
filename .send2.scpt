on paste_line(t)
	set the clipboard to t
	tell application "Terminal"
		activate
		set index of window id 4871 to 1
	end tell
	delay 0.8
	tell application "System Events"
		set fp to name of first application process whose frontmost is true
		if fp is not "Terminal" then error "front is " & fp
		keystroke "v" using command down
		delay 0.6
		key code 36
	end tell
end paste_line
paste_line("/model sonnet")
delay 3
paste_line("Read NEXT.md in this folder and do it now. Sonnet only from here to save usage.")
