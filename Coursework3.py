#----
#Q1--
#----

#Van der Pol equations are:
#dx/dt = x - 1/3x^3 - y
#dy/dt = mu^-1 x where mu>0

#First import numpy and matplotlib
import numpy as np
import matplotlib.pyplot as plt

#Define model parameter
mu=1.0 #mu must be >0

#Now define the timestep
dt = 0.01 #delta t in FE equations
T=50 #total simulation time
N = int(T/dt) #Integer number of timesteps needed

#-------------------------
#Create Arrays for x and y
#-------------------------

#create an array of time values from 0 to T
t = np.linspace(0, T, N)

#create arrays of 0s for both x(t) and y(t)
x_euler = np.zeros(N)
y_euler = np.zeros(N)


#Initial Conditions
x_euler[0] = 1
y_euler[0] = 0

#Note that (0,0) is an equilibrium point for the system so nothing would change
#hence the choice of (1,0)

#-----------------------
#Forward Euler Timestep-
#-----------------------

#loop through each timestep
for n in range(N-1):
    #compute dx/dt by VDP1
    dx = x_euler[n] - (1/3)*x_euler[n]**3 - y_euler[n]
    #do the same for dy/dt by VDP2
    dy = (1/mu)*x_euler[n]
#Now apply FE
#new vaule = current vaule + dt*derivative
    x_euler[n+1] = x_euler[n] + dt*dx
    y_euler[n+1] = y_euler[n] + dt*dy

#---------------
#MidPoint Method
#---------------

#arrays for midpoint
x_mid = np.zeros(N)
y_mid = np.zeros(N)

#Same ICs as before
x_mid[0] = 1
y_mid[0] = 0

#again start the loop
for n in range(N-1):
    #Derivatives at the current point
    dx = x_mid[n] - (1/3) * x_mid[n]**3 - y_mid[n]
    dy = (1/mu) * x_mid[n]

#estimate values at the midpoint using an euler step
    x_half = x_mid[n] + (dt/2) * dx 
    y_half = y_mid[n] + (dt/2) * dy

#now compute derivatives at midpoint
    dx_half = x_half - (1/3) * x_half**3 - y_half
    dy_half = (1/mu) * x_half 

#midpoint update
    x_mid[n+1] = x_mid[n] + dt * dx_half
    y_mid[n+1] = y_mid[n] + dt * dy_half

#----------------
#Comparison Plots
#----------------

#FE Vs Midpoint for x(t)
plt.figure()
plt.plot(t, x_euler, color="orange", linestyle="-" , linewidth=2.5,
         label="x(t) for Forward Euler")
plt.plot(t, x_mid, color="navy", linestyle="--", linewidth=2.5,
         label="x(t) for Midpoint Method")
plt.xlabel("Time")
plt.ylabel("x")
plt.xlim(0)
plt.title("Comparison of x(t) for Van der Pol System")
plt.legend(loc="upper left")
plt.show()

#FE Vs Midpoint for y(t)
plt.figure()
plt.plot(t, y_euler, label="y(t) for Forward Euler",color="orange", linestyle="-" , linewidth=2.5)
plt.plot(t, y_mid, label="y(t) for Midpoint Method",color="navy", linestyle="--" , linewidth=2.5)
plt.xlabel("Time")
plt.ylabel("y")
plt.xlim(0)
plt.title("Comparison of y(t) for Van der Pol System")
plt.legend(loc="upper left")
plt.show()

#FE vs Midpoint for Phase Portrait
plt.figure()
plt.plot(x_euler,y_euler, label="Forward Euler",color="orange", linestyle="-" , linewidth=2.5)
plt.plot(x_mid, y_mid, label="Midpoint Method", color="navy", linestyle="--" , linewidth=2.5)
plt.xlabel("x")
plt.ylabel("y")
plt.title("Phase Portrait Comparison for Van der Pol System")
plt.legend(loc="upper left")
plt.axis("equal")
plt.show()

#------
#Q1.1--
#------

#-------------------------------------
#Function implementing midpoint method
#-------------------------------------

#Need to create a function that integrates the VdP system
#from t=0 to t=T using timestep h
#func will return the value of x(T) which will
#use to measure the numerical error.
def midpoint_solver(h):

    N=int(T/h)

    #initial conditions
    x=1
    y=0

    for n in range(N):

        #deratives at the current point
        dx = x-(1/3)*x**3 - y
        dy= (1/mu)*x

        #midpoint estimates (half Euler Step)
        x_half = x + (h/2)*dx
        y_half = y + (h/2)*dy

        #now deratives at the midpoint
        dx_half = x_half - (1/3)*x_half**3 - y_half
        dy_half = (1/mu) * x_half

        #compute midpoint update
        x = x + h*dx_half
        y = y + h*dy_half

    return x #returns the x(T) value

#---------------------------
#Create a Reference solution
#---------------------------

#compute a highly accurate sol using a very
#small timestep with this value treated as 
#the true solution

h_ref=1e-5
x_ref=midpoint_solver(h_ref)

print("Reference Solution x(T)=", x_ref)

#----------------------------------
#Step sizes to test the convergence
#----------------------------------

#now need to compute x(T) for larger step sizes
#then compare to the xref

h_values=np.array([1e-4, 1e-3, 1e-2, 1e-1])
errors=[] #empty to store the error values for h 

#start the loop
for h in h_values:

    x_T = midpoint_solver(h) #compute numerical solution
    error = abs(x_T - x_ref) #from question 1.2

    errors.append(error)

errors=np.array(errors) #convert to NumPy array

#---------------------
#Create a log-log plot
#---------------------

#expected to have quadratic convergence
#this should appear on a log-log as a straight line
#with slope 2

plt.figure()
plt.loglog(h_values, errors, color="navy", linewidth=2.5)
plt.xlabel("Step Size h")
plt.ylabel("Error ε(h)")
plt.title("Convergence of Midpoint Method")
plt.grid(True)
plt.show()

#-----
#Q1.3-
#-----

#in this part, we need a function that simulates the VdP system
#using FE method for different mu values

mu=0.1


#zero arrays
x=np.zeros(N)
y=np.zeros(N)

#initial conditions near equil
x[0]=1
y[0]=0

#FE simulation
for n in range(N-1):

    dx = x[n] - (1/3)*x[n]**3 - y[n]
    dy = (1/mu)*x[n]
    
    x[n+1] = x[n] + dt*dx
    y[n+1] = y[n] + dt*dy

#------------------
#Plot x(t) and y(t)
#------------------

plt.figure()

plt.plot(t, x, label="x(t)", color="navy")
plt.plot(t, y, label="y(t)", color="orange")

plt.xlabel("Time")
plt.ylabel("Solution")
plt.title(f"Time Evolution of Van der Pol System (μ = {mu})")
plt.legend()
plt.show()


#------------------------------
#Phase Portraits plus Nucllines
#------------------------------
plt.figure(figsize=(6.4,4.8), dpi=100)

#trajectory
plt.plot(x, y, color="navy", linewidth=2.5, label="Trajectory")

#nullcline dx/dt = 0
#implies that y=x-1/3x**3
x_vals = np.linspace(-3,3,400)  #solution values bounce between approx -2 and 2
y_null = x_vals - (1/3)*x_vals**3

plt.plot(x_vals, y_null,label="x-nullcline = 0", color="orange", linewidth=2.5)

#nullcline dy/dt = 0
#x=0
plt.axvline(0, color="grey", linestyle="--", label="y-nullcline = 0")

plt.xlabel("x")
plt.ylabel("y")
plt.title(f"Phase Plane of Van der Pol System (μ = {mu})")
plt.legend()
plt.axis("equal")
plt.xlim(-3,3)
plt.ylim(-7,7)
plt.show()

#---
#Q2-
#---
#Initial Values
I = [0,0.25,0.5,0.75,1,1.25,1.5,1.75,2]

def midpoint(x, y, smu, i):
    p = 0
    mx, my, mu = x, y, smu
    mxs, mys, mts = [mx], [my], [0]
    t = 0.01
    I = i
    a, b = 0.8, 0.7

    while p < 100:                 # 50 for phase plots and 100 for timeplots
        mdx = (mx-((mx**3)/3)-my) + I
        mdy = (mx-a*my+b)/mu
 
        mid_x = mx + 0.5 * t * mdx
        mid_y = my + 0.5 * t * mdy

        mid_dx = (mid_x-((mid_x**3)/3)-mid_y) + I
        mid_dy = (mid_x-a*mid_y+b)/mu

        mx += t * mid_dx
        my += t * mid_dy
        
        p += t

        mts.append(p)
        mxs.append(mx)
        mys.append(my)
        
    return mxs, mys, mts

xspace = np.linspace(-10.0,10.0,1000)


def nullclines (i):
    I = i
    yspace1, yspace2 = [], []
    yint1, yint2 = 0, 0

    for q in xspace:
        yint1 = (q+0.7)/0.8
        yspace1.append(yint1)
        yint2 = q-(q**3)/3+I
        yspace2.append(yint2)

    return yspace1, yspace2
    

for n in I:
    
    c, d, y = midpoint(0, 0, 10, n)
    yvalues1, yvalues2 = nullclines(n)
    
    #plt.plot(y, c, label=f"Midpoint x, I = {n}", linestyle = "-")
    #plt.plot(y, d, label=f"Midpoint y, I = {n}", linestyle = "-")
    plt.plot(c, d, label=f"I = {n}", linestyle = "-")
    #plt.plot(xspace, yvalues1, linestyle = "--")
    #plt.plot(xspace, yvalues2, label=f"Nullcline for I = {n}", linestyle = "--")
    
plt.legend(loc = "upper left")
plt.grid()
plt.title("Midpoint phase planes for many I's")
plt.xlabel("x")
plt.ylabel("y")
plt.xlim(-2,2.5)
plt.ylim(-1,3)
plt.show()

null1, null2 = nullclines(0)
xvalues, yvalues, time = midpoint(0, 0, 10, 0)

plt.plot(xspace, null1)
plt.plot(xspace, null2)
plt.plot(xvalues, yvalues)
plt.xlim(-2,2.5)
plt.ylim(-1,3)
plt.grid()
plt.show()