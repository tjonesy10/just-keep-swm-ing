(define (domain production-cell)
  (:action arrive
    :precondition (and (queue <= 2))
    :effect (and (increase (queue) 1)))
  (:action complete
    :precondition (and (machine == 'running') (wear != 0))
    :effect (and (assign (machine) down) (increase (finished) 1) (increase (wear) 1)))
  (:action complete
    :precondition (and (machine != 'idle') (wear == 0))
    :effect (and (assign (machine) idle) (increase (finished) 1) (increase (wear) 1)))
  (:action repair
    :precondition (and (wear > 2))
    :effect (and (assign (machine) idle) (decrease (wear) 3)))
  (:action repair
    :precondition (and (machine == 'down') (wear == 2))
    :effect (and (assign (machine) idle) (decrease (wear) 2)))
  (:action ship
    :precondition (and (finished != 0))
    :effect (and (decrease (finished) 1) (increase (shipped) 1)))
  (:action start
    :precondition (and (machine == 'idle') (queue != 0))
    :effect (and (assign (machine) running) (decrease (queue) 1)))
