tell application "Terminal"
 activate
 set frontmost of window id 3845 to true
end tell
delay 0.5
tell application "System Events" to key code 53
delay 0.8
tell application "System Events" to keystroke "/exit"
delay 0.6
tell application "System Events" to key code 36
delay 4