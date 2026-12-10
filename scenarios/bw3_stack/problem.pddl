; Scenario bw3_stack (project B6, v0.1) -- GROUND TRUTH, read only by the environment.
; Cube A = red, cube B = blue, cube C = green (blocks are named by colour, as in the
; upstream SYMBOLIZER Blocksworld data, so that the upstream renderer colours them).
; Initial: all three cubes on the table.  Goal: blue at the bottom, green on blue, red on green.
(define (problem bw3_stack) (:domain blocks_operator_actions)
  (:objects
        red - block
        blue - block
        green - block
  )
(:init
        (clear red)
        (clear blue)
        (clear green)
        (ontable red)
        (ontable blue)
        (ontable green)
        (handempty)
)
(:goal (and
        (on green blue)
        (on red green)))
)
