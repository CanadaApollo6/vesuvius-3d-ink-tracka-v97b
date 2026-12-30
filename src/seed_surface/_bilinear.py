"""Closest point on a bilinear patch in 3D, including all four closed edges."""

import numpy as np
from numba import njit


@njit
def _value(coeff, degree, x):
    y = coeff[degree]
    for j in range(degree - 1, -1, -1):
        y = x * y + coeff[j]
    return y


@njit
def _roots(coeff):
    """Bracket sign changes in (0,1) using extrema of successive derivatives."""
    n = 5
    while n and coeff[n] == 0.0:
        n -= 1
    roots = np.empty(5)
    count = 0
    if not n:
        return roots, count
    # A derivative root without a sign change does not split a monotone
    # interval. A minimum of the squared distance does change sign, unless
    # the distance is constant, in which case an edge attains it too.
    work = np.empty(6)
    buf = np.empty(5)
    for degree in range(1, n + 1):
        for i in range(degree + 1):
            c = coeff[i + n - degree]
            for j in range(i + 1, i + 1 + n - degree):
                c *= j
            work[i] = c
        start, fa, found = 0., work[0], 0
        for j in range(count + 1):
            end = roots[j] if j < count else 1.
            fb = _value(work, degree, end)
            if (fa < 0 < fb) or (fb < 0 < fa):
                lo, hi = start, end
                for _ in range(46):
                    mid = .5 * (lo + hi)
                    fm = _value(work, degree, mid)
                    if fm == 0.:
                        lo, hi = mid, mid
                        break
                    if (fm > 0.) == (fa > 0.):
                        lo = mid
                    else:
                        hi = mid
                buf[found] = .5 * (lo + hi)
                found += 1
            elif j < count and fb == 0.:
                buf[found] = end
                found += 1
            start, fa = end, fb
        roots, buf, count = buf, roots, found
    return roots, count


@njit
def closest(q, corners):
    """Return (squared distance, u, v). Corners are ordered 00, 10, 01, 11."""
    best, u, v = np.inf, 0., 0.
    for edge in range(4):
        i = 2 * edge if edge < 2 else edge - 2
        j = i + (1 if edge < 2 else 2)
        top, bottom = 0., 0.
        for k in range(3):
            delta = corners[j, k] - corners[i, k]
            top += (q[k] - corners[i, k]) * delta
            bottom += delta * delta
        t = min(1., max(0., top / bottom)) if bottom else 0.
        dist = 0.
        for k in range(3):
            r = (corners[i, k] - q[k]) + t * (corners[j, k] - corners[i, k])
            dist += r * r
        if dist < best:
            best = dist
            u = t if edge < 2 else float(edge - 2)
            v = float(edge) if edge < 2 else t

    # At fixed v the residual is A(v)+u B(v), with A=a+cv and B=b+dv.
    # Eliminate u by projecting onto that line. Half the derivative of
    # |A|² - (A·B)² / |B|², multiplied by |B|⁴, has degree at most five.
    # Keep the two polynomials N=A·B, D=B·B in ascending coefficient order.
    n = np.zeros(3)
    den = np.zeros(3)
    ac, cc = 0., 0.
    for k in range(3):
        a = corners[0, k] - q[k]
        b = corners[1, k] - corners[0, k]
        c = corners[2, k] - corners[0, k]
        d = (corners[3, k] - corners[2, k]) - b
        ac += a*c
        cc += c*c
        n[0] += a*b
        n[1] += a*d + b*c
        n[2] += c*d
        den[0] += b*b
        den[1] += 2*b*d
        den[2] += d*d
    # (ac+cc v)D² - N'N D + 0.5 D'N²
    poly = np.zeros(6)
    for i in range(3):
        for j in range(3):
            poly[i+j] += ac*den[i]*den[j] - n[1]*n[i]*den[j] + .5*den[1]*n[i]*n[j]
            poly[i+j+1] += cc*den[i]*den[j] - 2*n[2]*n[i]*den[j] + den[2]*n[i]*n[j]
    roots, count = _roots(poly)
    for j in range(count):
        y = roots[j]
        top, bottom = 0., 0.
        for k in range(3):
            x0 = corners[0, k] - q[k] + y * (corners[2, k] - corners[0, k])
            delta = ((1-y) * (corners[1, k] - corners[0, k])
                     + y * (corners[3, k] - corners[2, k]))
            top -= delta * x0
            bottom += delta * delta
        if not 0. < top < bottom:  # Includes B=0, already checked on the edges.
            continue
        x = top / bottom
        dist = 0.
        for k in range(3):
            low = corners[0, k] - q[k] + x * (corners[1, k] - corners[0, k])
            high = corners[2, k] - q[k] + x * (corners[3, k] - corners[2, k])
            dist += ((1-y)*low + y*high)**2
        if dist < best:
            best, u, v = dist, x, y
    return best, u, v
