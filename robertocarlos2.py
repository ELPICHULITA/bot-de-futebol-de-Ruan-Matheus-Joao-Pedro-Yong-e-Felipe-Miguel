"""Roberto Carlos FC — jogador adaptativo para duelos RoboCup Soccer 2D."""
import argparse
import cmath
import math
import re
import socket

DEG = math.pi / 180
OBJECT = re.compile(r'\(\(([^()]*)\)\s+([^()]*)\)')
FLAGS = {"f c": 0j, "f c t": -34j, "f c b": 34j}
for side, sign in (("l", -1), ("r", 1)):
    FLAGS["g " + side] = complex(52.5 * sign, 0)
    FLAGS["f p " + side + " c"] = complex(36 * sign, 0)
    for edge, vertical in (("t", -1), ("b", 1)):
        FLAGS[f"f {side} {edge}"] = complex(52.5 * sign, 34 * vertical)
        FLAGS[f"f g {side} {edge}"] = complex(52.5 * sign, 7.01 * vertical)
        FLAGS[f"f p {side} {edge}"] = complex(36 * sign, 20.16 * vertical)
        for n in range(10, 51, 10):
            FLAGS[f"f {edge} {side} {n}"] = complex(n * sign, 39 * vertical)
        for n in range(10, 31, 10):
            FLAGS[f"f {side} {edge} {n}"] = complex(57.5 * sign, n * vertical)
        FLAGS[f"f {edge} 0"] = complex(0, 39 * vertical)
        FLAGS[f"f {side} 0"] = complex(57.5 * sign, 0)


def limit(x, low, high):
    return min(high, max(low, x))


def angle(z):
    return cmath.phase(z) / DEG


def observations(msg):
    result = {}
    for name, data in OBJECT.findall(msg):
        parts = data.split()
        if len(parts) >= 2:
            try:
                result[{"B":"b","P":"p"}.get(name,name)] = cmath.rect(float(parts[0]), float(parts[1]) * DEG)
            except ValueError:
                continue
    return result


def locate(objects, side):
    """Weighted rigid alignment of observed landmarks to field coordinates."""
    weight=0.
    local=field=cross=0j
    count=0
    for key,ray in objects.items():
        marker=FLAGS.get(key)
        if marker is None:
            continue
        w=1/(1+.1*abs(ray))**2
        point=side*marker
        weight+=w
        local+=w*ray
        field+=w*point
        cross+=w*ray.conjugate()*point
        count+=1
    if not count:
        return None
    local/=weight
    field/=weight
    for key,normal in LINE_NORMALS:
        if key in objects:
            tangent=angle(objects[key])
            if abs(tangent)<1:continue
            rot=side*normal*cmath.rect(1,(math.copysign(90,tangent)-tangent)*DEG)
            point=field-local*rot
            if abs(point.real)<53.5 and abs(point.imag)<35:return point,rot
    rot=cross-weight*local.conjugate()*field
    if count<2 or abs(rot)<.5:return None
    rot/=abs(rot)
    return field-local*rot,rot


LINE_NORMALS=(("l r",1),("l l",-1),("l b",1j),("l t",-1j))

OUTLET_LANES = tuple((d,cmath.rect(1,d*DEG)) for d in (-55,-32,-15,0,15,32,55))


class Tendencies:
    """Online estimates. One sample per observed release or possession."""
    def __init__(self):
        self.left = self.right = 2.0
        self.press = self.space = 2.0
        self.last_release = self.last_pressure = -100

    def release(self, tick, dy):
        if tick - self.last_release < 6 or abs(dy) < .25:
            return
        self.left = .96 * self.left + (dy < 0)
        self.right = .96 * self.right + (dy > 0)
        self.last_release = tick

    def pressure(self, tick, distance):
        if tick - self.last_pressure < 8:
            return
        self.press = .95 * self.press + (distance < 5)
        self.space = .95 * self.space + (distance >= 5)
        self.last_pressure = tick

    @property
    def lateral(self):
        return (self.right - self.left) / (self.right + self.left)

    @property
    def urgency(self):
        return self.press / (self.press + self.space)


class Player:
    def __init__(self, side, team):
        self.side = 1 if side == "l" else -1
        self.letter, self.team = side, team
        self.model = Tendencies()
        self.rival_speed = .85
        self.stamina = 8000.0
        self.effort = 1.0
        self.speed_samples = 0
        self.last_action_tick = None
        self.mode = "before_kick_off"
        self.start_x = -.46 if side=="l" else -11
        self.reset()

    def reset(self):
        self.pos, self.rot = complex(self.start_x,0), 1+0j
        self.ball = self.rival = None
        self.bt = self.rt = self.pt = -100
        self.velocity = 0j
        self.rival_velocity = 0j
        self.body_speed = 0j
        self.observed_motion = None
        self.kicked = -100
        self.restart_pending = False
        self.control_start=None
        self.contact_tick=-100
        self.receive_since = None
        self.await_release = False

    def referee(self, mode):
        if mode.startswith("goal_") and re.fullmatch(r"goal_[lr]_\d+", mode):
            self.mode = "before_kick_off"
            self.start_x = -11 if mode.split("_")[1] == self.letter else -.46
            self.reset()
            return f"(move {self.start_x} 0)"
        if mode.startswith("kick_off_"):
            self.await_release = mode != "kick_off_"+self.letter
            self.receive_since = None
        if mode != "play_on":
            self.restart_pending = False
        self.mode = mode
        if mode == "before_kick_off":
            self.reset()
            return f"(move {self.start_x} 0)"


    def see(self, tick, objects):
        fit = self.frame_fit
        if not fit:
            elapsed = min(2, max(0, tick - getattr(self, "last_sense_tick", tick)))
            self.pos += self.body_speed * self.rot * elapsed
        self.last_sense_tick = tick
        if fit:
            self.pos, self.rot = fit
            self.pt = tick
        else:
            # Even a single flag corrects heading while the last position is fresh.
            landmarks = [(abs(v), v, self.side * FLAGS[k]) for k,v in objects.items()
                         if k in FLAGS and abs(v) > 1]
            if landmarks:
                _, v, p = min(landmarks, key=lambda item: item[0])
                d = (p-self.pos)/v
                if abs(d) > .01:
                    self.rot = d/abs(d)
        rel = objects.get("b")
        rivals = [v for k,v in objects.items() if (k == "p" or k.startswith("p "))
                  and not k.startswith(f'p "{self.team}"')]
        other = min(rivals, key=abs) if rivals else None
        previous_rival, previous_rt = self.rival, self.rt
        if other is not None:
            self.rival, self.rt = self.pos + self.rot*other, tick
            dt_r = tick-previous_rt
            if fit and previous_rival is not None and 0 < dt_r <= 4:
                v = (self.rival-previous_rival)/dt_r
                if abs(v) <= 1.6:
                    self.rival_velocity = .5*self.rival_velocity + .5*v
                    if abs(v) > .45:
                        self.rival_speed = limit(.95*self.rival_speed+.05*abs(v),.65,1.2)
                        self.speed_samples += 1
        doppler = getattr(self,"observed_rival_motion",None)
        if other is not None and doppler is not None and fit:
            measured = (doppler+self.body_speed)*self.rot
            if abs(measured)<1.35:
                self.rival_velocity = .7*measured+.3*self.rival_velocity
        age = tick-self.rt
        rival = self.rival+self.rival_velocity*min(age,3) if age <= 12 and self.rival is not None else None
        if self.mode == "before_kick_off":
            return None
        if self.mode != "play_on":
            if self.mode == "drop_ball":
                return None
            if not self.mode.endswith("_"+self.letter):
                # Defend a dead ball on the line between its position and our goal.
                if self.mode.startswith(("kick_off","corner_kick","kick_in","free_kick","goal_kick","indirect_free_kick")):
                    if rel is None:
                        return "(turn 105)"
                    spot = self.pos + self.rot*rel
                    line = -52.5-spot
                    block = spot + 22*line/max(.1,abs(line))
                    block = complex(limit(block.real,-50,-.8 if self.mode.startswith("kick_off") else 50),
                                    limit(block.imag,-32,32))
                    if abs(block-self.pos) > 1.5:
                        return self.run_to(block)
                    if abs(angle(rel)) > 12:
                        return f"(turn {angle(rel):.1f})"
                return None
        if rel is None:
            if self.ball is not None and tick-self.bt <= 16 and abs(self.ball-self.pos) > 1:
                predicted = self.ball+self.velocity*((1-.94**(tick-self.bt))/.06)
                bearing = angle((predicted-self.pos)/self.rot)
                if abs(bearing) > 12:
                    return f"(turn {bearing:.1f})"
            return "(turn 105)"
        ball = self.pos + self.rot*rel
        dt = tick-self.bt
        old_ball = self.ball
        old_velocity = self.velocity
        velocity = 0j
        if self.ball is not None and 0 < dt <= 4 and fit:
            estimate = (ball-self.ball)/dt
            if abs(estimate) <= 3.4:
                velocity = .7*estimate + .3*self.velocity
                if (self.mode == "play_on" and tick-self.kicked > 5 and
                    previous_rival is not None and self.bt-previous_rt in range(3)
                    and abs(previous_rival-self.ball) < 2 and abs(estimate) > .8
                    and abs(estimate-self.velocity) > .55):
                    self.model.release(tick, estimate.imag)
        if self.observed_motion is not None:
            measured = (self.body_speed + self.observed_motion)*self.rot
            if abs(measured) < 3.4:
                velocity = .8*measured + .2*velocity
        if (self.mode == "play_on" and old_ball is not None and 0 < dt <= 3
                and previous_rival is not None and self.bt-previous_rt in range(3)
                and abs(previous_rival-old_ball)<2.1 and abs(old_ball-self.pos)>2
                and tick-self.kicked>5 and tick-self.last_observed_release>7
                and abs(velocity-old_velocity*.94**dt)>.6 and abs(velocity)>.85):
            self.examples.append((self.situation(old_ball),velocity/abs(velocity)))
            self.examples = self.examples[-70:]
            context = self.release_context(old_ball)
            toward_goal = (-52.5-old_ball)/max(.01,abs(-52.5-old_ball))
            observed = velocity / abs(velocity) / toward_goal
            old,count = self.release_models.get(context,(0j,0.))
            self.release_models[context] = (.93*old+observed,.93*count+1)
            self.last_observed_release=tick
        self.ball, self.bt, self.velocity = ball, tick, velocity
        if self.restart_pending and self.mode == "play_on":
            # Wait for another touch after our restart. Approach the passing lane.
            touched = (rival is not None and abs(rival-ball) < 1.1
                       and tick-self.kicked > 2)
            changed_course = (tick-self.kicked > 5 and 0 < dt <= 3
                              and self.observed_motion is not None
                              and abs(velocity-old_velocity*.94**dt) > .8)
            if touched or changed_course:
                self.restart_pending = False
            elif tick-self.kicked > 1:
                if rival is not None:
                    their_time,receive=self.race(rival,self.rival_velocity,ball,velocity,self.rival_speed,.5)
                    if their_time<39:
                        ball=receive
                support = ball + min(21, max(6,abs(ball+52.5)*.30))*self.passing_lane(ball)
                if abs(support-self.pos) < 1.4:
                    return f"(turn {angle(rel):.1f})" if abs(angle(rel))>10 else None
                return self.run_to(support)
        if abs(rel) <= .93:
            if tick-self.pt > 6:
                goal_name = "g r" if self.side == 1 else "g l"
                if goal_name in objects:
                    return f"(kick 100 {angle(objects[goal_name]):.1f})"
            return self.with_ball(tick, ball, rival)
        if tick-self.pt > 6:
            return f"(turn {angle(rel):.1f})" if abs(angle(rel)) > 12 else "(dash 95)"
        if self.mode == "play_on" and 1.085 < abs(rel) < 6:
            return self.run_to(ball)
        target = ball
        for steps in range(1,45):
            target = ball + velocity * ((1-.94**steps)/.06)
            target = complex(limit(target.real,-52,52),limit(target.imag,-33.7,33.7))
            turn_cost = abs(angle((target-self.pos)/self.rot))/80
            if abs(target-self.pos) <= max(0,steps-turn_cost)*.95+.65:
                break
        if (rival is not None and abs(rival-ball) < 2.4 and abs(rel) > 5
                and self.pos.real < ball.real and velocity.real > -1):
            # Block the line to goal, shifted toward the rival's observed exit side.
            goalward = (-52.5-ball) / max(.1, abs(-52.5-ball))
            total,count=self.delay_model[ball.real>0]
            delay=total/count
            distance=limit(3.6-delay,.6,3.0)
            target = ball + distance*self.passing_lane(ball)
        if abs(rel)>1.15 and self.mode=="play_on":
            aim = (52.5-target)/max(.01,abs(52.5-target))
            target -= .48*aim
        if self.mode == "play_on" and abs(rel) < 12 and (rival is None or abs(rival-ball)>1.3 or abs(rel)<4):
            return self.pursuit(ball,velocity,target)
        return self.run_to(target)


def play(args):
    address = (socket.gethostbyname(args.host), args.port)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.settimeout(5)
        sock.sendto(f"(init {args.team} (version 19))\0".encode(), address)
        data, peer = sock.recvfrom(65535)
        match = re.fullmatch(r"\(init ([lr]) (\d+) (\w+)\)", data.rstrip(b"\0").decode())
        if not match:
            raise RuntimeError("Servidor respondeu: "+data.decode(errors="replace"))
        player = RobertoCarlos(match[1], args.team)
        player.mode = match[3]
        sock.connect(peer)
        def send(command):
            if command:
                sock.send((command+"\0").encode())
        send("(gaussian_see)")
        send("(change_view narrow high)")
        if player.mode == "before_kick_off":
            send(player.formation())
        print(f"{args.team} conectado | lado {match[1]} | camisa {match[2]}", flush=True)
        try:
            while True:
                msg = sock.recv(65535).rstrip(b"\0").decode()
                if msg.startswith("(server_param "):
                    decay = re.search(r"\(ball_decay ([0-9.]+)\)",msg)
                    if decay and 0<float(decay[1])<1:
                        player.ball_decay=float(decay[1])
                        player.travel=[(1-player.ball_decay**t)/(1-player.ball_decay) for t in range(24)]
                elif msg.startswith("(see "):
                    tick = int(msg.split()[1].rstrip(")"))
                    if tick == player.last_action_tick and player.mode == "play_on":
                        continue
                    player.last_action_tick = tick
                    objects = observations(msg)
                    rates = re.search(r"\(\(b\) [^ ()]+ [^ ()]+ ([-+.0-9eE]+) ([-+.0-9eE]+)",msg)
                    player.observed_motion = None
                    if rates and abs(objects.get("b",0)) > .01:
                        rel = objects["b"]
                        radial = float(rates[1])
                        tangent = float(rates[2])*DEG*abs(rel)
                        player.observed_motion = rel/abs(rel)*complex(radial,tangent)
                    player.observed_rival_motion = None
                    player.observed_facing = None
                    for name, fields in OBJECT.findall(msg):
                        tokens=fields.split()
                        if name.startswith("p ") and len(tokens)>=6 and not name.startswith(f'p "{args.team}"'):
                            try:
                                player.observed_facing = float(tokens[4])*DEG
                                ray = objects.get(name,0j)
                                if abs(ray)>.05:
                                    radial, angular = map(float,tokens[2:4])
                                    player.observed_rival_motion = ray/abs(ray)*complex(radial,angular*DEG*abs(ray))
                            except ValueError:
                                pass
                            break
                    action = player.see(tick, objects)
                    send(player.budget(action,tick))
                    player.after_command(action,tick)
                    neck_action=player.track_ball(objects.get("b"),action)
                    if neck_action:send(neck_action)
                elif msg.startswith("(sense_body "):
                    energy = re.search(r"\(stamina ([^ ()]+) ([^ ()]+)",msg)
                    if energy:
                        player.stamina=float(energy[1])
                        player.effort=float(energy[2])
                    neck = re.search(r"\(head_angle ([-+.0-9]+)\)",msg)
                    if neck:player.look_angle=float(neck[1])
                    motion = re.search(r"\(speed ([^ ()]+) ([^ ()]+)\)",msg)
                    if motion:
                        player.body_speed = cmath.rect(float(motion[1]),(float(motion[2])+player.look_angle)*DEG)
                elif msg.startswith("(hear "):
                    parts = msg.strip("()").split()
                    if len(parts) == 4 and parts[2] == "referee":
                        if parts[3] == "time_over":
                            break
                        send(player.referee(parts[3]))
                elif msg == "(think)":
                    send("(done)")
        finally:
            print(f"Viés lateral {player.model.lateral:+.2f} | "
                  f"pressão estimada {player.model.urgency:.0%} | "
                  f"amostras de corrida {player.speed_samples} | "
                  f"saídas rivais memorizadas {len(player.examples)}", flush=True)
            try:
                send("(bye)")
            except OSError:
                pass


class Orion(Player):
    def __init__(self, side, team):
        super().__init__(side, team)
        self.errors = [0.7, 0.7, 0.7]
        self.forecast = None
        self.forecasts_scored = 0
        self.opening_value = [0.0,0.0,0.0]
        self.opening_count = [0,0,0]
        self.active_opening = None
        self.last_facing = None
        self.observed_facing = None
        self.release_models = {}
        self.examples = []
        self.delay_model={True:(6.,3.), False:(6.,3.)}
        self.kickoff_speeds=[]
        self.open_samples = []
        self.open_seen = False
        self.last_observed_release = -100

    def reset(self):
        super().reset()
        self.forecast = None

    def hypotheses(self, rival, ball):
        toward = ball - rival
        pursuit = self.rival_speed * toward / max(0.1, abs(toward))
        guard = ball + 4 * (52.5-ball) / max(.1, abs(52.5-ball))
        block = guard-rival
        return self.rival_velocity, pursuit, self.rival_speed*block/max(1, abs(block))


    def see(self, tick, objects):
        self.frame_fit = locate(objects, self.side)
        if self.look_angle:
            neck=cmath.rect(1,self.look_angle*DEG)
            if self.frame_fit:
                position, gaze = self.frame_fit
                self.frame_fit = position, gaze/neck
            objects.update((name,ray*neck) for name,ray in objects.items())
            if self.observed_motion is not None:self.observed_motion*=neck
            if getattr(self,"observed_rival_motion",None) is not None:self.observed_rival_motion*=neck
        if self.frame_fit and self.observed_facing is not None:
            self.last_facing=tick,self.frame_fit[1]*cmath.rect(1,self.observed_facing+self.look_angle*DEG)
        rel = objects.get("b")
        command = super().see(tick, objects)
        if (rel is not None and self.mode == "play_on" and not self.restart_pending
                and .93 < abs(rel) <= 1.075 and tick-self.pt <= 5):
            rival = self.rival if tick-self.rt <= 10 else None
            return self.with_ball(tick,self.ball,rival)
        if self.await_release and self.mode == "play_on":
            self.await_release = False
            self.receive_since = tick
            self.open_seen = False
        if (self.receive_since is not None and not self.open_seen and self.ball is not None
                and rel is not None and 1 <= tick-self.receive_since <= 7 and self.velocity.real < -.25):
            self.open_samples.append(limit(self.velocity.imag / -self.velocity.real,-1,1))
            self.kickoff_speeds.append(abs(self.velocity))
            self.kickoff_speeds=self.kickoff_speeds[-7:]
            self.open_samples = self.open_samples[-7:]
            self.open_seen = True
        if (self.receive_since is not None and self.mode=="play_on" and rel is not None
                and 0 <= tick-self.receive_since <= 12 and abs(rel)>1.05
                and self.velocity.real<-.6 and self.ball.real>self.pos.real+1.2):
            # Cut across the flight of the restart without turning away from the ball.
            fraction = (self.pos.real-self.ball.real)/self.velocity.real
            if 0<fraction<16:
                crossing = self.ball+self.velocity*fraction
                destination=self.ball+self.velocity*min(fraction,3.2)
                return self.run_to(destination)
        if self.mode == "kick_off_"+("r" if self.letter=="l" else "l"):
            if rel is None:
                return "(turn 65)"
            # Wait outside the centre circle, facing the kicker to see the release.
            if self.open_samples and abs(self.pos.real) > 9.5:
                ordered=sorted(self.open_samples)
                slope=ordered[len(ordered)//2]
                target_y=limit(-self.pos.real*slope,-5,5)
                depth=-limit(8+4*sorted(self.kickoff_speeds)[len(self.kickoff_speeds)//2],10,19)
                if abs(depth-self.pos.real)>1.3 and self.pos.real < -9.5:
                    return self.run_to(complex(depth,target_y),60)
                if abs(target_y-self.pos.imag)>.6:
                    return self.run_to(complex(self.pos.real,target_y),55)
            if abs(angle(rel)) > 9:
                return f"(turn {angle(rel):.2f})"
            if self.pos.real > -10:
                return "(dash -75)"
            return None
        if self.active_opening is not None and self.ball is not None:
            _,start = self.active_opening
            if tick-start>=40:
                pressure = 0 if self.rival is None else limit((abs(self.rival-self.ball)-abs(self.pos-self.ball))/12,-1,1)
                self.finish_opening(limit(.016*self.ball.real+.6*pressure,-1,1))
        # Learn the interval between the rival gaining control and releasing the ball.
        if self.mode=="play_on" and self.ball is not None and rel is not None:
            contact=self.rival is not None and tick-self.rt<=2 and abs(self.rival-self.ball)<1.6
            if contact and (self.control_start is None or tick-self.contact_tick>2):
                self.control_start=tick
                self.control_context=self.ball.real>0
            if contact:
                self.contact_tick=tick
            if self.control_start is not None and self.last_observed_release==tick:
                duration=tick-self.control_start
                if 0<duration<18:
                    total,count=self.delay_model[self.control_context]
                    self.delay_model[self.control_context]=(.9*total+duration,.9*count+1)
                self.control_start=None
            if tick-self.contact_tick>4:
                self.control_start=None
        if (self.mode=="play_on" and not self.restart_pending and rel is not None and
                self.rival is not None and tick-self.rt<3 and abs(self.rival-self.ball)<1.7
                and 1.09<abs(rel)<1.93 and abs(angle(rel))<24 and self.pos.real<self.ball.real):
            goal=angle((52.5-self.ball)/self.rot)
            if abs(goal)<55 and abs(rel.imag)<.42:
                return f"(tackle {goal:.1f} false)"
        return command

    def run_to(self, target, power=100):
        rel = (target-self.pos)/self.rot
        correction = rel - 1.35*self.body_speed
        direction = angle(correction)
        if abs(direction)<58 or abs(rel)<6:
            return f"(dash {min(power,max(25,abs(correction)*175)):.1f} {direction:.1f})"
        if abs(direction)>150 and abs(rel)<7:
            return f"(dash {-min(95,power)})"
        return f"(turn {limit(direction*(1+5*abs(self.body_speed)),-180,180):.1f})"


    def carry(self,tick,ball,rival):
        # Choose the longest reachable self-pass with a head start at the next touch.
        rel=(ball-self.pos)/self.rot
        accel=2.7*(1-.25*abs(angle(rel))/180-.25*limit((abs(rel)-.385)/.7,0,1))
        toward=(52.5-ball)/max(.01,abs(52.5-ball))
        best=None
        for theta in (-48,-32,-17,0,17,32,48):
            lane=toward*cmath.rect(1,theta*DEG)
            for t in (4,7,11,16,22):
                head_start=self.pos + self.body_speed*self.rot
                reach=max(1,(t-1.5-abs(angle(lane/self.rot))/100)*.94)
                meet=head_start+reach*lane
                if abs(meet.imag)>31:
                    continue
                v=(meet-ball)*(.06/(1-.94**t))
                impulse=v-self.velocity
                if abs(impulse)>accel:
                    continue
                margin=12
                if rival is not None:
                    for k in range(1,t+1,2):
                        bp=ball+v*((1-.94**k)/.06)
                        gap=abs(bp-rival-self.rival_velocity*min(k,2))-.95*max(0,k-1)-1
                        margin=min(margin,gap)
                score=1.1*(meet.real-ball.real)-.18*abs(meet.imag)+3*min(4,margin)-.18*t
                if best is None or score>best[0]:
                    best=score,impulse
        if best is None:
            return self.escape(tick,ball,rival,False)
        self.kicked=tick
        return f"(kick {100*abs(best[1])/accel:.2f} {angle(best[1]/self.rot):.2f})"

    def escape(self,tick,ball,rival,restart):
        # Compare long outlets by progress, interception time and where the race ends.
        forward=(52.5-ball)/max(.01,abs(52.5-ball))
        rel=(ball-self.pos)/self.rot
        accel=2.7*(1-.25*abs(angle(rel))/180-.25*limit((abs(rel)-.385)/.7,0,1))
        motion=self.predicted_motion(rival,ball) if rival is not None else 0j
        best=(-math.inf,0,0)
        for offset in (-59,-40,-27,-16,-7,0,7,16,27,40,59):
            lane=forward*cmath.rect(1,offset*DEG)
            for speed in ((2.9,) if restart else (1.1,1.65,2.2,2.9)):
                impulse=speed*lane-self.velocity
                scale=min(1,accel/max(.01,abs(impulse)))
                v=self.velocity+scale*impulse
                ours=other=50
                capture=ball
                for t in range(2,43,2):
                    p=ball+v*((1-.94**t)/.06)
                    if abs(p.imag)>33.3 or abs(p.real)>52:
                        break
                    if rival is not None and other==50 and abs(p-rival-motion*min(2,t))<1.05+.94*max(0,t-1):
                        other=t
                    if ours==50 and abs(p-self.pos-self.body_speed*self.rot)<.95+.97*max(0,t-1.2-abs(angle(lane/self.rot))/135):
                        ours=t
                        capture=p
                    if ours!=50 and other!=50:
                        break
                score=1.7*(capture.real-ball.real)+3.6*limit(other-ours,-14,9)-.27*ours-.23*abs(capture.imag)
                if restart:
                    score+=.75*(p.real-ball.real)
                best=max(best,(score,scale*abs(impulse)/accel*100,angle(impulse/self.rot)))
        self.kicked=tick
        return f"(kick {best[1]:.2f} {best[2]:.2f})"

    def finish_opening(self,reward):
        if self.active_opening is None:
            return
        arm,_ = self.active_opening
        self.opening_value[arm] = .8*self.opening_value[arm]+reward
        self.opening_count[arm] = .8*self.opening_count[arm]+1
        self.active_opening = None

    def referee(self,mode):
        if re.fullmatch(r"goal_[lr]_\d+",mode):
            self.finish_opening(1 if mode.split("_")[1]==self.letter else -1)
        return super().referee(mode)


    def pursuit(self, ball, velocity, target):
        return self.run_to(target)

    def budget(self,action,tick):
        """Price dash energy according to reserves and proximity of a duel."""
        if not action or not action.startswith("(dash "):
            return action
        tokens=action.strip("()").split()
        power=float(tokens[1])
        distance=abs(self.ball-self.pos) if self.ball is not None else 30
        contest=self.rival is not None and tick-self.rt<8 and abs(self.rival-self.pos)<9
        cost=abs(power)*(2 if power<0 else 1)
        reserve=2800
        # A reserve is useful only if it can be spent on a race for the ball.
        own=abs(self.pos-self.ball) if self.ball is not None else 100
        opp=abs(self.rival-self.ball) if self.rival is not None and self.ball is not None and tick-self.rt<10 else 100
        capacity=47+53*limit((self.stamina-reserve)/2300,0,1)
        if self.mode=="play_on" and own<16 and abs(own-opp)<9 and self.stamina>reserve-200:
            capacity=100
        if self.restart_pending and self.stamina<6500 and own<9:
            capacity=min(capacity,55)
        if self.stamina<reserve-250:
            capacity=min(capacity,42)
        if cost<=capacity:
            return action
        tokens[1]=f"{power*capacity/cost:.2f}"
        return "("+ " ".join(tokens)+")"

    def release_context(self,ball):
        # Near/far goal and the side of pressure distinguish clearances from shots.
        pressure = (self.pos-ball)/(-52.5-ball or 1)
        return (ball.real>0, pressure.imag>0)

    def situation(self,ball):
        relative = (self.pos-ball)/max(3,abs(self.pos-ball))
        return (ball.real/48,ball.imag/28,relative.real,relative.imag)

    def passing_lane(self,ball):
        if ball in self.lanes:
            return self.lanes[ball]
        answer=self.estimate_lane(ball)
        self.lanes[ball]=answer
        return answer

    def estimate_lane(self,ball):
        direct=(-52.5-ball)/max(.01,abs(-52.5-ball))
        vector,count=self.release_models.get(self.release_context(ball),(0j,0))
        prior=direct*(2+vector)/max(.1,abs(2+vector))
        if not self.examples:
            return prior/max(.1,abs(prior))
        now=self.situation(ball)
        prediction=2*prior
        neighbors=sorted(((sum((a-b)**2 for a,b in zip(now,features)),index,direction)
                          for index,(features,direction) in enumerate(self.examples)),
                         key=lambda item:item[0])[:6]
        for distance,index,direction in neighbors:
            weight=math.exp(-2*distance-.015*(len(self.examples)-1-index))
            prediction+=weight*direction
        return prediction/max(.1,abs(prediction))

    def setup_shot(self, tick, ball, rival):
        """Plan a controllable first touch and a shot one cycle later."""
        if self.mode!="play_on" or self.kicked==tick-1 or not 12<abs(52.5-ball)<50:
            return None
        if rival is not None and abs(rival-ball)<2.7:
            return None
        axis=(52.5-ball)/abs(52.5-ball)
        cap=self.kick_capacity(ball-self.pos)
        next_pos=self.pos+self.rot*self.body_speed
        best=None
        for lead in (.54,.85,.99):
            offset=lead*axis
            place=next_pos+offset
            drift=place-ball
            push=drift-self.velocity
            if abs(push)>cap:continue
            # Only prepare when the following strike can reach the goal line.
            path=52.65-place
            lane=path/abs(path)
            forward=drift*self.ball_decay/lane
            next_cap=self.kick_capacity(offset)
            if abs(forward.imag)>=next_cap:continue
            speed=min(3.,forward.real+math.sqrt(next_cap**2-forward.imag**2))
            reserve=speed-abs(path)*(1-self.ball_decay)
            if reserve<.21:continue
            if rival is not None:
                projected=((rival-place)/lane).real/max(speed,.1)
                if 0<projected<14 and abs(((rival-place)/lane).imag)<1.5 and abs(rival-place)<4:
                    continue
            if best is None or best[0]<reserve:best=reserve,push
        if best:
            self.kicked=tick
            return f"(kick {100*abs(best[1])/cap:.2f} {angle(best[1]/self.rot):.2f})"
        return None

    def kick_capacity(self,offset):
        return 2.7*(1-.25*abs(angle(offset/self.rot))/180-.25*limit((abs(offset)-.385)/.7,0,1))

    def plan_touch(self,tick,ball,rival):
        """Test centre and opposite corners at the defender's crossing time."""
        goal=52.65+0j
        if abs(goal-ball)*(1-self.ball_decay)>3.07:
            return None
        cap=self.kick_capacity(ball-self.pos)
        loss=1-self.ball_decay
        best=None
        for y in (0,-4.85,4.85):
            path=goal+1j*y-ball
            distance=abs(path)
            if distance<.001:continue
            lane=path/distance
            moving=self.velocity/lane
            if abs(moving.imag)>=cap:continue
            boost=math.sqrt(cap*cap-moving.imag*moving.imag)
            speed=min(3,moving.real+boost)
            reserve=speed-loss*distance
            if reserve<.13:continue
            end=math.log(reserve/speed)/math.log(self.ball_decay)
            gap=9.
            if rival is not None:
                defender=rival+1.6*self.rival_velocity
                along=limit(((defender-ball)/lane).real,0,distance)
                cross=math.log1p(-loss*along/speed)/math.log(self.ball_decay)
                for t in (1.,cross,min(end,cross+2),end):
                    p=ball+lane*speed*(1-self.ball_decay**t)/loss
                    gap=min(gap,abs(p-defender)-1.05-self.rival_speed*max(0,t-1.35))
            grade=min(6,gap)+.9*reserve-.08*end-.17*abs(y)
            if best is None or grade>best[0]:
                best=grade,gap,lane*complex(boost,-moving.imag)
        if best and (best[1]>-.85 or abs(goal-ball)<17):
            self.kicked=tick
            return f"(kick 100 {angle(best[2]/self.rot):.2f})"
        if rival is None or abs(rival-ball)>3.7:
            return self.setup_shot(tick,ball,rival)
        return None


class Atlas(Orion):
    """Predict the next ball carrier and contest the best reachable point."""

    def __init__(self, side, team):
        super().__init__(side, team)
        self.movement_errors = {}
        self.last_prediction = None
        self.rival_predictions = 0

    def reset(self):
        super().reset()
        self.last_prediction = None

    def movement_key(self, rival, ball):
        return (abs(rival-ball) < 3, ball.real < 0)

    def trajectories(self, rival, ball):
        velocity = self.rival_velocity
        def heading(target):
            ray = target-rival
            return self.rival_speed*ray/max(.1,abs(ray))
        return (velocity, heading(ball), heading(ball+4*self.passing_lane(ball)),
                heading(ball+self.velocity*4), heading(-52.5+0j), 0j)

    def predicted_motion(self, rival, ball):
        estimates = self.trajectories(rival, ball)
        key = self.movement_key(rival, ball)
        errors = self.movement_errors.get(key, [0.6]*len(estimates))
        weights = [math.exp(-4*error) for error in errors]
        return sum(w*v for w,v in zip(weights, estimates))/sum(weights)

    def see(self, tick, objects):
        command = super().see(tick, objects)
        if self.mode != "play_on":
            self.last_prediction = None
        if self.mode == "play_on" and self.rt == tick and self.pt == tick and "b" in objects:
            if self.last_prediction:
                prev, pos, key, estimates = self.last_prediction
                dt = tick-prev
                actual = (self.rival-pos)/max(1,dt)
                if 1 <= dt <= 3 and abs(actual)<1.6:
                    errors = self.movement_errors.setdefault(key,[.6]*len(estimates))
                    for i, estimate in enumerate(estimates):
                        errors[i] = .89*errors[i]+.11*abs(estimate-actual)
                    self.rival_predictions += 1
            key = self.movement_key(self.rival,self.ball)
            self.last_prediction = tick,self.rival,key,self.trajectories(self.rival,self.ball)
        if ("b" not in objects or self.ball is None or tick-self.pt>3
                or self.mode!="play_on" or self.restart_pending or abs(objects["b"])<=1.1):
            return command
        if abs(objects["b"])<6 or self.rival is None or tick-self.rt>6:
            return command
        ball,rival=self.ball,self.rival
        distance=abs(ball-self.pos)
        # Challenge a moving opponent at the anticipated release, protecting goal side.
        if abs(rival-ball)<3 and 3<distance<32 and self.pos.real<ball.real+2:
            motion=self.predicted_motion(rival,ball)
            lane=self.passing_lane(ball)
            delay_sum,weight=self.delay_model[ball.real>0]
            delay=limit(delay_sum/weight,1,4)
            danger=limit((22-ball.real)/40,0,1)
            block=ball+motion*min(delay,2)+lane*(1.1+2.5*danger)
            if abs(block-self.pos)>1.5:
                return self.run_to(block)
        return command


    def pursuit(self,ball,velocity,target):
        # For a loose ball calculate the earliest reachable crossing on its path.
        if abs(velocity)>.28:
            for t in range(1,31):
                point=ball+velocity*((1-.94**t)/.06)
                if abs(point.real)>52.3 or abs(point.imag)>33.8:
                    break
                displacement=point-self.pos-self.body_speed*self.rot
                delay=abs(angle(displacement/self.rot))/125
                if abs(displacement) <= .78+max(0,t-delay)*.98:
                    return self.run_to(point)
        return super().pursuit(ball,velocity,target)


class Sentinela(Atlas):
    """Field player that estimates shot danger with a decaying-ball race."""
    guard_depth = 0.82
    opening_angle = 45
    opening_power = 100
    safety_margin = -1


    def defend_run(self, point, ball):
        target=(point-self.pos)/self.rot
        facing=(ball-self.pos)/self.rot
        # Backpedal while watching a nearby shooter when the adjustment is small.
        if abs(target)<7 and abs(angle(target))>145 and abs(angle(facing))<40:
            return f"(dash {-min(100,30*abs(target)):.1f})"
        return self.run_to(point)


    def see(self,tick,objects):
        command=super().see(tick,objects)
        rel=objects.get("b")
        if self.mode!="play_on" or self.restart_pending or rel is None or self.ball is None:
            return command
        if abs(rel)<6 or tick-self.pt>3:
            return command
        ball=self.ball
        goal=-52.5+0j
        # A visible incoming shot takes precedence over marking the kicker.
        v=self.velocity
        if v.real<-.24:
            fraction=(goal.real-ball.real)/v.real
            if 0<fraction<1/.06 and abs(ball.imag+v.imag*fraction)<8:
                time,point=self.race(self.pos,self.body_speed*self.rot,ball,v,.99,.7)
                if time==39:
                    point=complex(-51.4,limit(ball.imag+v.imag*fraction,-6.8,6.8))
                return self.defend_run(point,ball)
        if self.rival is None or tick-self.rt>7:
            return command
        rival=self.rival+self.rival_velocity*min(2,tick-self.rt)
        our_t,our_ball=self.race(self.pos,self.body_speed*self.rot,ball,v,.98,.7)
        opp_t,opp_ball=self.race(rival,self.rival_velocity,ball,v,self.rival_speed,.5)
        if our_t<=opp_t+self.safety_margin or abs(rival-ball)>15 and opp_t>10:
            return command
        # Opponent reaches the ball first. Choose between pressure and covering
        # both posts using the angle bisector, biased toward observed releases.
        left=(goal+6.6j-opp_ball)
        right=(goal-6.6j-opp_ball)
        bisector=left/max(.01,abs(left))+right/max(.01,abs(right))
        bisector/=max(.01,abs(bisector))
        lane=.78*bisector+.22*self.passing_lane(opp_ball)
        # Cover the likely shooting cone from the goal side of the ball.
        # Far from the goal the rival still has to carry it into range.
        goal_distance=abs(opp_ball-goal)
        depth=limit(goal_distance*.66,2,22) if ARMS[self.strategy][3] else limit(goal_distance*.82,3,28)
        point=opp_ball+depth*lane
        point=complex(limit(point.real,-50.8,20),limit(point.imag,-30,30))
        if abs(self.pos-opp_ball)<5 and self.pos.real<opp_ball.real-1:
            point=opp_ball+1.3*lane
        if abs(point-self.pos)<1.1:
            return self.run_to(opp_ball) if abs(rival-ball)<2.5 else command
        return self.defend_run(point,ball)

    def opening(self,tick,ball):
        arm=max(range(3),key=lambda i:(self.opening_value[i]+(.8,.65,.25)[i])/
                (self.opening_count[i]+1)+.18/math.sqrt(self.opening_count[i]+1))
        side=1 if self.rival is None or self.rival.imag<=0 else -1
        angle_off=(self.opening_angle,-self.opening_angle,self.opening_angle*.45)[arm]*side
        self.kicked=tick
        self.restart_pending=True
        self.active_opening=arm,tick
        return f"(kick {self.opening_power} {angle((52.5-ball)/self.rot)+angle_off:.2f})"


class Fenix(Sentinela):
    """Online field-position model plus a score-aware first-touch planner."""
    risk_weight = 2.4
    opening_angle = 32
    opening_power = 100
    lead_bonus = 1.2

    def __init__(self, side, team):
        super().__init__(side, team)
        self.ball_decay = .94
        self.score = {"l": 0, "r": 0}
        self.zone_motion = {}
        self.touch_rewards = {}
        self.trial = None
        self.history_frame = None

    def referee(self, mode):
        goal = re.fullmatch(r"goal_([lr])_(\d+)", mode)
        if goal:
            self.score[goal[1]] = int(goal[2])
            if self.trial:
                self.reward(1 if goal[1] == self.letter else -1)
        if mode != "play_on":
            self.trial = None
            self.history_frame = None
            self.kick_forecast = None
        return super().referee(mode)

    def goal_difference(self):
        return self.score[self.letter]-self.score["r" if self.letter=="l" else "l"]

    def zone(self, point):
        return (0 if point.real < -17.5 else 2 if point.real > 17.5 else 1,
                -1 if point.imag < -11 else 1 if point.imag > 11 else 0)

    def after_command(self, action, tick):
        # Preserve a short-lived odometry prediction through visual occlusion.
        if self.ball is None or self.bt!=tick or not action or not action.startswith("(kick "):
            return
        power,direction=map(float,action[6:-1].split())
        acceleration=self.kick_capacity(self.ball-self.pos)*power/100
        velocity=self.velocity+self.rot*cmath.rect(acceleration,direction*DEG)
        self.kick_forecast=(tick,self.ball,velocity*min(1,3/max(.01,abs(velocity))))

    def recover_ball(self,tick):
        if self.ball is None or not 0<tick-self.bt<=10:
            return None
        start,ball,v=self.bt,self.ball,self.velocity
        guess=getattr(self,"kick_forecast",None)
        if guess and guess[0]==start:
            start,ball,v=guess
        elapsed=tick-start
        ahead=ball+v*((1-self.ball_decay**elapsed)/(1-self.ball_decay))
        if abs(ahead.imag)>34.5 or abs(ahead.real)>53:
            return None
        rel=(ahead-self.pos)/self.rot
        bearing=angle(rel)
        if abs(bearing)<16:
            if abs(rel)>4 and elapsed<=3:
                return "(dash 70)"
            return None
        return f"(turn {limit(bearing*(1+5*abs(self.body_speed)),-180,180):.2f})"

    def reward(self, value):
        _,_,key = self.trial
        total,count = self.touch_rewards.get(key,(0.,0.))
        self.touch_rewards[key] = (.85*total+limit(value,-1,1),.85*count+1)
        self.trial = None

    def see(self,tick,objects):
        action = super().see(tick,objects)
        if self.mode!="play_on" or self.ball is None:
            return action
        rel=objects.get("b")
        if (not self.restart_pending and rel is not None and self.pt==tick and
                1.09<abs(rel)<1.72 and rel.real>0 and abs(rel.imag)<.55):
            duel=self.rival is not None and tick-self.rt<=3 and abs(self.rival-self.ball)<2.6
            if duel and self.pos.real<self.ball.real and self.ball.real>4:
                target_y=-4.3 if self.rival.imag>=self.ball.imag else 4.3
                target=complex(52.5,target_y)
                direction=angle((target-self.ball)/self.rot)
                if abs(direction)<38 and abs(target-self.ball)<34:
                    return f"(tackle {direction:.1f} false)"
        if "b" not in objects and self.mode=="play_on":
            recovery=self.recover_ball(tick)
            if recovery:
                return recovery
        if self.rt==tick and self.pt==tick and "b" in objects:
            if self.history_frame is not None:
                before,origin,key = self.history_frame
                elapsed=tick-before
                if 0<elapsed<=3:
                    motion=(self.rival-origin)/elapsed
                    if abs(motion)<1.45:
                        total,count=self.zone_motion.get(key,(0j,0.))
                        self.zone_motion[key]=(.9*total+motion,.9*count+1)
            self.history_frame=tick,self.rival,self.zone(self.ball)
        if self.trial and "b" in objects:
            start,origin,key=self.trial
            if tick-start>=14:
                race_advantage=0
                if self.rival is not None and tick-self.rt<=6:
                    race_advantage=limit((abs(self.rival-self.ball)-abs(self.pos-self.ball))/7,-1,1)
                self.reward(.55*race_advantage+.45*(self.ball.real-origin.real)/12)
        return action

    def predicted_motion(self,rival,ball):
        forecast=super().predicted_motion(rival,ball)
        motion,count=self.zone_motion.get(self.zone(ball),(0j,0.))
        return (forecast*16+motion)/(16+count)

    def race(self,origin,motion,ball,velocity,speed,delay):
        # Bound the first possible contact by the maximum closing speed.
        # The final field crossing is also checked after a skipped interval.
        carried=origin+2*motion
        if abs(ball+velocity-origin-motion)<=.95+speed*max(0,1-delay):
            first=ball+velocity
            if abs(first.real)<=52.5 and abs(first.imag)<=34:return 1,first
        closing=abs(velocity)+speed
        t=max(2,min(37,int((abs(ball-carried)-.95)/max(.1,closing))))
        decay=self.ball_decay
        factor=decay**t
        point=ball+velocity*((1-factor)/(1-decay))
        drift=velocity*factor
        while t<=37 and abs(point.real)<=52.5 and abs(point.imag)<=34:
            gap=abs(point-carried)-.95-speed*max(0,t-delay)
            if gap<=0:return t,point
            step=max(1,min(38-t,int(gap/(abs(drift)+speed))))
            if step==1:
                point+=drift
                drift*=decay
            else:
                factor=decay**step
                point+=drift*((1-factor)/(1-decay))
                drift*=factor
            t+=step
        return 39,point

    def budget(self,action,tick):
        if (action and action.startswith("(dash ") and self.mode=="play_on"
                and self.ball is not None and self.rival is not None and tick-self.rt<5
                and self.stamina>2400 and abs(self.ball-self.pos)<13):
            ours=abs(self.pos-self.ball)
            theirs=abs(self.rival-self.ball)
            if abs(ours-theirs)<4 and ours>1.2:
                return action
        return super().budget(action,tick)

    def with_ball(self,tick,ball,rival):
        if self.mode.startswith("kick_off_"):
            return self.opening(tick,ball)
        if self.restart_pending and self.mode=="play_on":
            return None
        if self.mode!="play_on":
            self.restart_pending=True
            return self.escape(tick,ball,rival,True)
        shot=self.plan_touch(tick,ball,rival)
        if shot:
            return shot
        if ball.real>15 and rival is not None:
            # Shift a blocked shot past the defender, then attack the exposed post.
            delta=52.6-ball
            lane=delta/max(.01,abs(delta))
            cap=self.kick_capacity(ball-self.pos)
            r=(rival-ball)/lane
            if 0<r.real<abs(delta) and abs(r.imag)<7:
                flank=-1 if r.imag>=0 else 1
                best=None
                for side in (flank,-flank):
                    for lead in (3.,6.,9.):
                        point=ball+lane*complex(lead,side*(2+.55*lead))
                        if abs(point.imag)>32 or point.real>51:continue
                        n=min(16,max(3,math.ceil(abs(point-self.pos))+1))
                        v=(point-ball)/self.travel[n]
                        push=v-self.velocity
                        if abs(push)>cap:continue
                        gap=min(abs(ball+v*self.travel[t]-rival-self.rival_velocity*min(t,2))-.94*t for t in (1,n//2,n))
                        value=min(6,gap)*2+lead-.13*n
                        if gap>.7 and (best is None or value>best[0]):best=value,push
                if best:
                    self.kicked=tick
                    return f"(kick {100*abs(best[1])/cap:.2f} {angle(best[1]/self.rot):.2f})"
        if rival is None or abs(rival-ball)>18:
            return self.carry(tick,ball,rival)
        capacity=self.kick_capacity(ball-self.pos)
        heading=(52.5-ball)/max(.01,abs(52.5-ball))
        motion=self.predicted_motion(rival,ball)
        urgency=self.risk_weight+self.lead_bonus*(self.goal_difference()>0)+1.0*(ball.real<-20)
        best=None
        if self.policy!=1:
            for degrees,rotation in OUTLET_LANES:
                lane=heading*rotation
                category=0 if abs(degrees)<20 else (1 if degrees>0 else -1)
                key=self.zone(ball),category
                total,count=self.touch_rewards.get(key,(0.,0.))
                for power in (1.25,1.85,2.45,3.0):
                    push=power*lane-self.velocity
                    push*=min(1,capacity/max(.01,abs(push)))
                    velocity=self.velocity+push
                    ours,meet=self.race(self.pos,self.body_speed*self.rot,ball,velocity,.96,
                                        1.4+abs(angle(lane/self.rot))/110)
                    theirs,cut=self.race(rival,motion,ball,velocity,self.rival_speed,.8)
                    if ours==39:
                        continue
                    margin=limit(theirs-ours,-12,7)
                    progress=abs(52.5-ball)-abs(52.5-meet)
                    edge=max(0,abs(meet.imag)-26)
                    next_shot=limit((42-abs(52.5-meet))/6,0,3)
                    score=urgency*margin+progress-.14*ours-.8*edge+next_shot+3*total/(count+2)
                    if best is None or score>best[0]:
                        best=score,push,key
        else:
            near_goal=abs(52.5-ball)
            for degrees,rotation in OUTLET_LANES:
                lane=heading*rotation
                key=self.zone(ball),0 if abs(degrees)<20 else (1 if degrees>0 else -1)
                total,count=self.touch_rewards.get(key,(0.,0.))
                turn_cost=abs(angle(lane/self.rot))/125
                for steps in (4,9,16,23):
                    meet=self.pos+self.body_speed*self.rot+lane*(.67+.97*max(0,steps-1.1-turn_cost))
                    if abs(meet.imag)>32.6 or abs(meet.real)>51.8:continue
                    velocity=(meet-ball)/self.travel[steps]
                    push=velocity-self.velocity
                    if abs(push)>capacity or abs(velocity)>3:continue
                    cut=9.
                    for t in (1,steps//2,steps):
                        ahead=ball+velocity*self.travel[t]
                        delta=ahead-rival-motion*min(t,2)
                        turn=0.
                        if self.last_facing and self.rt-self.last_facing[0]<=2:
                            turn=abs(angle(delta/self.last_facing[1]))/100
                        cut=min(cut,abs(delta)-1.1-self.rival_speed*max(0,t-turn))
                    progress=near_goal-abs(52.5-meet)
                    score=progress+urgency*cut-.16*steps-.45*max(0,abs(meet.imag)-22)+3*total/(2+count)
                    if best is None or score>best[0]:
                        best=score,push,key
        if best is None:
            return self.escape(tick,ball,rival,False)
        if self.trial is None:
            self.trial=tick,ball,best[2]
        self.kicked=tick
        return f"(kick {100*abs(best[1])/capacity:.2f} {angle(best[1]/self.rot):.2f})"


class Argos(Fenix):
    """Choose a receiving position and intercept using observed ball flight."""
    receive_depth=18.
    lateral_gain=-0.4
    opening_angle=21.

    def __init__(self,side,team):
        super().__init__(side,team)
        self.receive_model=[]
        self.sampled_restart=False
        if side=="r":
            self.start_x=-self.receive_depth
            self.pos=complex(self.start_x,0)

    def formation(self):
        if self.start_x>-9:
            return f"(move {self.start_x} 0)"
        # Reconstruct the typical diagonal at our depth with a bounded offset.
        slopes=sorted(slope for slope,speed in self.receive_model)
        slope=slopes[len(slopes)//2] if slopes else 0
        speeds=sorted(speed for slope,speed in self.receive_model)
        depth=self.receive_depth
        if speeds:
            depth=limit(self.receive_depth+4*(speeds[len(speeds)//2]-2),11,31)
        self.start_x=-depth
        lateral=limit(depth*slope*self.lateral_gain,-7,7)
        self.pos=complex(-depth,lateral)
        return f"(move {-depth:.2f} {lateral:.2f})"

    def referee(self,mode):
        command=super().referee(mode)
        if mode.startswith("kick_off_"):
            self.sampled_restart=False
        if command and command.startswith("(move "):
            return self.formation()
        return command

    def receive(self,tick,relative):
        if relative is None or self.ball is None or self.receive_since is None:
            return None
        elapsed=tick-self.receive_since
        if self.mode!="play_on" or not 0<=elapsed<=32 or self.velocity.real>-.35:
            return None
        if not self.sampled_restart and 1<=elapsed<=7 and self.pt==tick:
            slope=limit(self.velocity.imag/-self.velocity.real,-1.8,1.8)
            self.receive_model.append((slope,abs(self.velocity)))
            self.receive_model=self.receive_model[-9:]
            self.sampled_restart=True
        if abs(relative)<6 or tick-self.pt>3:
            return None
        time,meet=self.race(self.pos,self.body_speed*self.rot,self.ball,self.velocity,.98,1.2)
        if time>=39:
            return None
        # Approach from behind the ball to face the direction of the next attack.
        offset=(52.5-meet)/max(.1,abs(52.5-meet))
        desired=(meet-.36*offset-self.pos)/self.rot-self.body_speed
        if abs(desired)<.7 and abs(relative)>2:
            return "(turn 0)"
        direction=angle(desired)
        if abs(direction)<110 and abs(relative)<25:
            return f"(dash 100 {direction:.1f})"
        return self.run_to(meet)

    def see(self,tick,objects):
        command=super().see(tick,objects)
        rel=objects.get("b")
        their_side="r" if self.letter=="l" else "l"
        if self.mode=="kick_off_"+their_side:
            if rel is None:
                return "(turn 65)"
            if abs(angle(rel))>10:
                return f"(turn {angle(rel):.1f})"
            return None
        intercept=self.receive(tick,rel)
        return intercept if intercept else command


ARMS = ((16.0, -0.7, 32.0, True), (15.0, -0.95, 23.0, False), (20.0, -0.8, 27.0, False))

class RobertoCarlos(Argos):
    """Contextual action selection with match-local goal and territory feedback."""
    def __init__(self, side, team):
        super().__init__(side, team)
        self.rival_name=""
        self.strategy=0
        self.policy=1
        self.look_angle = 0.
        self.travel=[(1-.94**t)/.06 for t in range(24)]
        self.lanes = {}
        self.restart_values = {}
        self.played_restart = None
        self.receiving_depths = []

    def see(self, tick, objects):
        if not self.rival_name:
            for name in objects:
                if name.startswith('p "') and not name.startswith(f'p "{self.team}"'):
                    self.rival_name=name.split('"')[1]
                    self.strategy={"SentinelaFC":1,"FenixFC":2}.get(self.rival_name,0)
                    self.policy=1
                    self.receive_depth=18 if self.policy==1 else 27
                    break
        self.lanes.clear()
        action = super().see(tick, objects)
        if self.mode != "play_on" or self.restart_pending:
            return action
        relative = objects.get("b")
        if relative is None:
            # In narrow view a large blind turn can skip an entire sector.
            if action == "(turn 105)":
                return "(turn 54)"
            return action
        distance = abs(relative)
        if not 1.085 < distance < 6 or (action and action.startswith("(tackle")):
            return action
        drift = self.velocity / self.rot
        # Project the first reachable point in body coordinates. This also
        # works with a close ball when global landmarks disappear.
        next_ball = relative
        for step in range(1, 10):
            next_ball += drift
            drift *= self.ball_decay
            if abs(next_ball - self.body_speed) < .85 + .91*step:
                break
        offset = next_ball - 1.4*self.body_speed
        if abs(offset)<.45 and distance>1.35:
            return action
        direction = angle(offset)
        if abs(direction)>145 and abs(offset)<4.5 and abs(angle(relative))<65:
            # Back into the interception while keeping the ball in sight.
            return f"(dash {-min(100,abs(offset)*125):.1f} {angle(-offset):.1f})"
        if abs(direction)>115 and abs(offset)>3.5:
            return self.run_to(self.pos + self.rot*next_ball)
        return f"(dash {min(100,max(38,125*abs(offset))):.1f} {direction:.1f})"

    def track_ball(self,relative,action):
        target=0.
        if self.mode=="play_on" and relative is not None and (self.policy!=2 or 1.2<abs(relative)<8):
            turn=0.
            if action and action.startswith("(turn "):
                turn=float(action[6:-1])/(1+5*abs(self.body_speed))
            ray=relative+self.velocity/self.rot-self.body_speed
            bound=22 if self.policy==1 else 32
            target=limit((angle(ray)-turn+180)%360-180,-bound,bound)
        change=target-self.look_angle
        if abs(change)>3:
            return f"(turn_neck {limit(change,-180,180):.1f})"

    def opening(self, tick, ball):
        if self.rival is not None and tick-self.rt <= 6:
            self.receiving_depths.append(abs(self.rival.real-ball.real))
            self.receiving_depths = self.receiving_depths[-5:]
        depths = sorted(self.receiving_depths)
        deep = bool(depths and depths[len(depths)//2] > 17)
        wide = bool(self.receive_model and abs(self.receive_model[-1][0]) > .75)
        context = deep, wide
        angles=(ARMS[self.strategy][2],53.,27.)
        priors = (.68,.14,.34) if not deep or wide else (.28,.68,.34)
        grades = []
        for i, prior in enumerate(priors):
            value, count = self.restart_values.get((context,i),(0.,0.))
            grades.append((value+1.7*prior)/(1.7+count))
        arm = max(range(len(angles)),key=grades.__getitem__)
        self.opening_angle = angles[arm]
        self.played_restart = context,arm,tick
        return super().opening(tick,ball)

    def referee(self,mode):
        match = re.fullmatch(r"goal_([lr])_\d+",mode)
        if match and self.played_restart:
            context,arm,_ = self.played_restart
            key = context,arm
            value,count = self.restart_values.get(key,(0.,0.))
            self.restart_values[key] = (.9*value+int(match[1]==self.letter), .9*count+1)
            self.played_restart = None
        elif mode.startswith("kick_off_") or mode in ("half_time","time_over"):
            self.played_restart = None
        return super().referee(mode)

    def formation(self):
        if self.start_x>-9:
            self.start_x=-1.35
            self.pos=complex(self.start_x,0)
            return "(move -1.35 0)"
        if self.strategy==0 and len(self.receive_model)>=2:
            slopes=sorted(abs(v) for v,_ in self.receive_model[-5:])
            index=1 if slopes[len(slopes)//2]>.80 else 2
        else:
            index=self.strategy
        depth,bias,_,_=ARMS[index]
        lateral=bias*depth
        if self.receive_model:
            recent=self.receive_model[-5:]
            # A shallow restart becomes reachable earlier. Shrink the lateral
            # estimate until several observations agree on its direction.
            slopes=sorted(s for s,_ in recent)
            median=slopes[len(slopes)//2]
            if sum(s*median>0 for s in slopes)/len(slopes)>=.66:
                lateral=.48*lateral+.52*depth*median
        self.start_x=-depth
        self.pos=complex(-depth,limit(lateral,-24,24))
        return f"(move {self.pos.real:.2f} {self.pos.imag:.2f})"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("team", nargs="?", default="RobertoCarlosFC")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6000)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_+-]{1,16}",args.team):
        parser.error("Nome de equipe inválido.")
    
    try:
        play(args)
    except KeyboardInterrupt:
        pass
    except (RuntimeError,OSError) as exc:
        parser.exit(1,f"Falha de conexão: {exc}\n")


if __name__ == "__main__":
    main()
